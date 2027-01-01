"""Identification and closed-loop trials on a Mac's measured CPU temperature."""

import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .mac_device import MAX_PERMILLE, PULSE_S, SAMPLE_S, MacThermalDevice
from .model import Vector

LAG = 8
DERATE = 0.65
CALIBRATION_STEP = 48
TEST_STEP = 56
BASELINE_SAMPLES = 26
UPDATE_EVERY = 4
WINDOW = 52
VALIDATION = 16
POWER_WINDOW = 24
POWER_VALIDATION = 12
POWER_CHECK_EVERY = 2
CENTERED_BLOCK = 8
TARGET_RISE_C = 2.0
MODES = ("fixed", "parameter", "temperature-only", "composed", "centered-power")
CASES = ("calibration", "gain", "lag", "compound")
ONE_SHOT_LIMIT_S = 12.0
Sink = Callable[[dict], None]


@dataclass(frozen=True)
class ThermalRates:
    cooling: float
    gain: float
    bias: float

    def vector(self) -> Vector:
        return np.array([self.cooling, self.gain, self.bias])


@dataclass(frozen=True)
class PowerRates:
    slope: float
    idle: float


@dataclass(frozen=True)
class ThermalArchive:
    nominal: ThermalRates
    derated: ThermalRates
    power_nominal: PowerRates = PowerRates(1.6, 0.14)
    power_derated: PowerRates = PowerRates(1.0, 0.14)

    @classmethod
    def read(cls, source: Path) -> "ThermalArchive":
        data = json.loads(source.read_text())
        if data["version"] != 1 or data["sample_s"] != SAMPLE_S:
            raise ValueError("Unexpected thermal archive version or sample period")
        rates = [ThermalRates(**data[key]) for key in ("nominal", "derated")]
        if any(not (0 < rate.cooling < 1 and 0 < rate.gain <= 4 and abs(rate.bias) <= 1.2) for rate in rates):
            raise ValueError("Thermal archive contains invalid model coefficients")
        power = [PowerRates(**data[key]) for key in ("power_nominal", "power_derated") if key in data]
        if len(power) not in (0, 2) or any(
            not (0 < item.slope <= 8 and 0 <= item.idle <= 4) for item in power
        ):
            raise ValueError("Thermal archive contains invalid power coefficients")
        return cls(*rates, *power)


def _climate(case: str, step: int) -> tuple[int, float]:
    if case == "calibration":
        if step < CALIBRATION_STEP:
            return 0, 1.0
        if step < 2 * CALIBRATION_STEP:
            return 0, DERATE
        return LAG, 1.0
    if step < TEST_STEP:
        return 0, 1.0
    return (LAG if case in ("lag", "compound") else 0, DERATE if case != "lag" else 1.0)


def _fit(x: Vector, change: Vector, prior: ThermalRates) -> ThermalRates:
    ridge = np.array([0.12, 0.055, 0.15])
    model = np.linalg.solve(x.T @ x + np.diag(ridge), x.T @ change + ridge * prior.vector())
    return ThermalRates(*map(float, np.clip(model, [0.02, 0.08, -1.2], [0.72, 4.0, 1.2])))


def _design(temperature: Vector, sent: Vector, indices: Vector, delay: int) -> Vector:
    return np.column_stack((-temperature[indices], sent[indices - delay], np.ones(len(indices))))


def _power_rate(sent: Vector, watts: Vector, prior: PowerRates) -> PowerRates:
    design = np.column_stack((sent, np.ones(len(sent))))
    ridge = np.diag([0.22, 0.12])
    fitted = np.linalg.solve(design.T @ design + ridge, design.T @ watts + ridge @ [prior.slope, prior.idle])
    return PowerRates(*map(float, np.clip(fitted, [0.05, 0.0], [8.0, 4.0])))


def calibrate_thermal(trace: Path, output: Path) -> dict:
    with trace.open() as handle:
        rows = [json.loads(line) for line in handle]
    if rows[0].get("mode") != "calibration" or rows[-1].get("status") != "finished":
        raise ValueError("Thermal archive requires a finished calibration trace")
    frames = [row for row in rows if row["type"] == "sample"]
    temp = np.array([row["estimate_c"] - rows[0]["baseline_c"] for row in frames])
    sent = np.array([row["requested"] for row in frames])
    watts = np.array([row["cpu_w"] for row in frames])
    warm = LAG + 4
    indices = (
        np.arange(warm, CALIBRATION_STEP - 1),
        np.arange(CALIBRATION_STEP + warm, 2 * CALIBRATION_STEP - 1),
        np.arange(2 * CALIBRATION_STEP + warm, len(temp) - 1),
    )
    prior = ThermalRates(0.12, 0.55, 0.0)
    early, derated, late = indices
    nominal = _fit(
        np.vstack((_design(temp, sent, early, 0), _design(temp, sent, late, LAG))),
        np.concatenate((temp[early + 1] - temp[early], temp[late + 1] - temp[late])),
        prior,
    )
    weak = _fit(_design(temp, sent, derated, 0), temp[derated + 1] - temp[derated], nominal)
    power_nominal = _power_rate(
        np.concatenate((sent[early], sent[late - LAG])),
        np.concatenate((watts[early + 1], watts[late + 1])),
        PowerRates(1.6, 0.14),
    )
    power_derated = _power_rate(sent[derated], watts[derated + 1], PowerRates(1.0, 0.14))
    result = {
        "version": 1,
        "sample_s": SAMPLE_S,
        "calibration_trace": str(trace),
        "nominal": asdict(nominal),
        "derated": asdict(weak),
        "power_nominal": asdict(power_nominal),
        "power_derated": asdict(power_derated),
        "fitted_transitions": [len(group) for group in indices],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


@dataclass(frozen=True)
class Forecast:
    delay: int
    rates: ThermalRates
    errors: tuple[float, float]

    @property
    def score(self) -> float:
        return sum(self.errors) / 2


def _centered_power(sent: Vector, watts: Vector) -> tuple[Vector, Vector, Vector, Vector]:
    """Profile the baseline and nonnegative gain inside each evidence block."""
    commands = sent.reshape(2, CENTERED_BLOCK)
    observations = watts.reshape(2, CENTERED_BLOCK)
    u = commands - commands.mean(axis=1, keepdims=True)
    y = observations - observations.mean(axis=1, keepdims=True)
    covariance = np.mean(u * y, axis=1)
    input_sd = np.sqrt(np.mean(u**2, axis=1))
    noise_sd = np.sqrt(np.mean(y**2, axis=1))
    slope = np.clip(covariance / np.maximum(input_sd**2, 1e-8), 0, 8)
    error = np.sqrt(np.mean((y - slope[:, None] * u) ** 2, axis=1))
    correlation = covariance / np.maximum(input_sd * noise_sd, 1e-8)
    return error, correlation, slope, input_sd


class ThermalController:
    """Fast duty command plus a slower, blocked comparison of actuator timing."""

    def __init__(self, mode: str, archive: ThermalArchive):
        self.mode = mode
        self.archive = archive
        self.rates = archive.nominal
        self.delay = 0
        self.integral = 0.0
        self.commands: list[float] = []
        self.readings: list[float] = []
        self.power: list[float] = []
        self.pending: int | None = None
        self.last_switch = -WINDOW
        self.evidence: tuple[float, float] | None = None
        self.power_evidence: tuple[float, float] | None = None

    def _forecasts(self, delay: int) -> Forecast:
        temperature, sent = np.asarray(self.readings), np.asarray(self.commands)
        k = len(sent)
        indices = np.arange(k - WINDOW, k)
        x = _design(temperature, sent, indices, delay)
        change = temperature[indices + 1] - temperature[indices]
        prior_options = (self.archive.nominal, self.archive.derated)
        forecasts = []
        for prior in prior_options:
            fit = _fit(x[:-VALIDATION], change[:-VALIDATION], prior)
            residuals = np.abs(x[-VALIDATION:] @ fit.vector() - change[-VALIDATION:])
            errors = tuple(float(mean) for mean in residuals.reshape(2, -1).mean(axis=1))
            forecasts.append(Forecast(delay, fit, errors))
        return min(forecasts, key=lambda candidate: candidate.score)

    def _confirm(self, alternative: int, supported: bool, k: int) -> bool:
        supported &= k - self.last_switch >= VALIDATION
        commit = supported and self.pending == alternative
        self.pending = alternative if supported and not commit else None
        if commit:
            self.delay = alternative
            self.last_switch = k
            if len(self.commands) >= WINDOW + LAG:
                self.rates = self._forecasts(alternative).rates
        return commit

    def _power_forecast(self, k: int, delay: int) -> tuple[float, float]:
        # Power measured at k summarizes the interval following command k-1.
        requested = np.asarray(self.commands)[k - POWER_WINDOW - delay : k - delay]
        actual = np.asarray(self.power[-POWER_WINDOW:])
        training = len(actual) - POWER_VALIDATION
        candidates = []
        for prior in (self.archive.power_nominal, self.archive.power_derated):
            rate = _power_rate(requested[:training], actual[:training], prior)
            predicted = rate.idle + rate.slope * requested[training:]
            residual = np.abs(actual[training:] - predicted)
            candidates.append(tuple(float(mean) for mean in residual.reshape(2, -1).mean(axis=1)))
        return min(candidates, key=sum)

    def _update(self, k: int) -> bool:
        alternate_delay = LAG if self.delay == 0 else 0
        if self.mode != "fixed" and k >= WINDOW + LAG and k % UPDATE_EVERY == 0:
            current = self._forecasts(self.delay)
            self.rates = current.rates
            self.evidence = (current.score, current.score)
            if self.mode == "temperature-only":
                alternate = self._forecasts(alternate_delay)
                self.evidence = (current.score, alternate.score)
                supported = np.std(self.commands[-VALIDATION - LAG :]) > 0.085 and all(
                    before - after > max(0.018, 0.09 * before)
                    for before, after in zip(current.errors, alternate.errors, strict=True)
                )
                return self._confirm(alternate_delay, supported, k)
        if self.mode == "composed" and k >= POWER_WINDOW + LAG and k % POWER_CHECK_EVERY == 0:
            current_power = self._power_forecast(k, self.delay)
            alternate_power = self._power_forecast(k, alternate_delay)
            self.power_evidence = (sum(current_power) / 2, sum(alternate_power) / 2)
            excited = np.std(self.commands[-POWER_VALIDATION - LAG :]) > 0.075
            supported = excited and all(
                before - after > max(0.05, 0.14 * before)
                for before, after in zip(current_power, alternate_power, strict=True)
            )
            return self._confirm(alternate_delay, supported, k)
        if self.mode == "centered-power" and k >= 2 * CENTERED_BLOCK + LAG and k % POWER_CHECK_EVERY == 0:
            window = 2 * CENTERED_BLOCK
            watts = np.asarray(self.power[-window:])
            commands = np.asarray(self.commands)
            old, *_ = _centered_power(commands[k - window - self.delay : k - self.delay], watts)
            new, correlation, slope, excitation = _centered_power(
                commands[k - window - alternate_delay : k - alternate_delay], watts
            )
            self.power_evidence = (float(old.mean()), float(new.mean()))
            supported = np.all(
                (old - new > np.maximum(0.04, 0.12 * old))
                & (correlation > 0.60)
                & (slope > 0.35 * self.archive.power_derated.slope)
                & (excitation > 0.05)
            )
            return self._confirm(alternate_delay, bool(supported), k)
        return False

    def act(self, temperature: float, power: float, target: float, probe: float) -> tuple[float, bool]:
        k = len(self.commands)
        self.readings.append(temperature)
        self.power.append(power)
        switched = self._update(k)
        rates = self.rates
        forecast = temperature
        for request in self.commands[-self.delay :] if self.delay else ():
            forecast += rates.bias - rates.cooling * forecast + rates.gain * request
        error = target - forecast
        feedforward = (rates.cooling * target - rates.bias) / rates.gain
        feedback = 0.21 * error
        previous = self.commands[-1] if self.commands else 0.0
        if switched:
            self.integral = float(np.clip(previous - feedforward - feedback - probe, -1, 1))
        raw = feedforward + feedback + self.integral + probe
        lower, upper = max(0.0, previous - 0.30), min(1.0, previous + 0.30)
        command = float(np.clip(raw, lower, upper))
        self.integral = float(np.clip(self.integral + 0.023 * error + 0.4 * (command - raw), -1, 1))
        self.commands.append(command)
        return command, switched


def _pulse_sequence(seed: int, steps: int, ticks: int) -> Vector:
    rng = np.random.default_rng(seed)
    sequence = rng.choice([-1.0, 1.0], size=(steps + ticks - 1) // ticks)
    return np.repeat(sequence, ticks)[:steps]


def thermal_trial(
    device: MacThermalDevice,
    case: str,
    mode: str,
    seed: int,
    seconds: float,
    archive: ThermalArchive | None,
    sink: Sink,
    probe_ticks: int = 4,
    *,
    inference: bool = False,
) -> dict:
    if not 50 <= seconds <= 125:
        raise ValueError("Thermal runs must be between 50 and 125 seconds")
    training = case == "calibration"
    if training and inference:
        raise ValueError("Inference requires a closed-loop thermal case")
    if training != (archive is None):
        raise ValueError("Use a thermal calibration archive for closed-loop tests")
    steps = int(seconds / SAMPLE_S)
    if training and steps < 3 * CALIBRATION_STEP:
        raise ValueError("Thermal calibration requires at least 72 seconds")
    if probe_ticks not in (1, 4):
        raise ValueError("Thermal probe duration must be one or four ticks")
    probe = _pulse_sequence(seed, steps, probe_ticks)
    power_mode = mode in ("composed", "centered-power")
    amplitude = 0.18 if probe_ticks == 1 else 0.12
    phase = "training" if training else "testing"
    scenario = f"Mac CPU thermal · {case}"
    if inference:
        phase, scenario = "inference", "Mac CPU thermal"
    with device:
        idle = [device.sample() for _ in range(BASELINE_SAMPLES)]
        baseline = float(np.median([sample.cpu_c for sample in idle[-10:]]))
        if baseline >= 59.0:
            raise RuntimeError("The idle CPU temperature is outside the thermal study's starting range")
        ceiling = min(68.0, baseline + 12.0)
        sink(
            {
                "type": "run",
                "source": "thermal",
                "status": "running",
                "phase": phase,
                "scenario": scenario,
                "mode": "calibration" if training else mode,
                "seed": seed,
                "baseline_c": baseline,
                "ceiling_c": ceiling,
                "target_c": baseline + TARGET_RISE_C,
                "sample_s": SAMPLE_S,
                "worker_budget_cpu_s": PULSE_S * MAX_PERMILLE / 1000,
                "trace_span_s": 35,
                "evidence_unit": "W" if power_mode and not training else "°C",
                "probe_ticks": probe_ticks,
                "archive_records": 0 if training else 3,
            }
        )
        controller = ThermalController(mode, archive) if archive else None
        raw_requested = []
        switches = []
        tracking = []
        timing = []
        delivered = []
        temperatures = []
        intervals = []
        smoothed = baseline
        first = None
        change_time = None
        previous = idle[-1].seconds
        for k in range(steps):
            sample = device.sample()
            first = sample.seconds if first is None else first
            interval = sample.seconds - previous
            previous = sample.seconds
            intervals.append(interval)
            if not 0 < interval <= 1.3 or sample.cpu_c >= ceiling:
                raise RuntimeError(
                    f"Thermal interlock at {sample.cpu_c:.2f} °C (limit {ceiling:.2f} °C), "
                    f"sample interval {interval:.3f} s"
                )
            smoothed = 0.45 * sample.cpu_c + 0.55 * smoothed
            target = TARGET_RISE_C * min(1.0, k / 12)
            start = time.perf_counter_ns()
            if controller is None:
                request, switched = 0.52 + 0.38 * probe[k], False
            else:
                request, switched = controller.act(
                    smoothed - baseline, sample.cpu_w, target, amplitude * probe[k]
                )
            elapsed_us = (time.perf_counter_ns() - start) / 1000
            truth_delay, truth_gain = _climate(case, k)
            raw_requested.append(request)
            applied = raw_requested[k - truth_delay] * truth_gain if k >= truth_delay else 0.0
            acknowledgment = device.heat(k, applied)
            estimate_delay = controller.delay if controller else None
            time_s = sample.seconds - first
            if k == TEST_STEP:
                change_time = time_s
            if switched:
                switches.append(
                    {"step": k, "time_s": time_s, "selected_delay": estimate_delay, "true_delay": truth_delay}
                )
            tracking.append(abs(smoothed - baseline - target))
            timing.append(elapsed_us)
            delivered.append(acknowledgment.cpu_s)
            temperatures.append(sample.cpu_c)
            evidence = None
            if controller:
                evidence = controller.power_evidence if power_mode else controller.evidence
            sink(
                {
                    "type": "sample",
                    "step": k,
                    "time": time_s,
                    "observed": [(smoothed - baseline + 3.0) / 12.0],
                    "target": [(target + 3.0) / 12.0],
                    "command": [applied],
                    "temperature_c": sample.cpu_c,
                    "estimate_c": smoothed,
                    "target_c": baseline + target,
                    "cpu_w": sample.cpu_w,
                    "requested": request,
                    "applied": applied,
                    "worker_cpu_s": acknowledgment.cpu_s,
                    "worker_elapsed_s": acknowledgment.elapsed_s,
                    "truth_delay": truth_delay,
                    "truth_gain": truth_gain,
                    "control_us": elapsed_us,
                    "controller": f"{estimate_delay * SAMPLE_S:g} s delay"
                    if controller
                    else "Calibration excitation",
                    "state": "control" if controller else "training",
                    "event": "phase-switch" if switched else None,
                    "guarded": False,
                    "intervention": not inference
                    and k in ((CALIBRATION_STEP, 2 * CALIBRATION_STEP) if training else (TEST_STEP,)),
                    "residual": evidence[0] if evidence else None,
                    "alternative": evidence[1] if evidence else None,
                    "parameters": controller.rates.vector().tolist() if controller else [],
                }
            )
    change = truth_delay > 0 and not training
    after = [event for event in switches if event["step"] >= TEST_STEP]
    first_correct = bool(after and after[0]["selected_delay"] == truth_delay and change)
    detection = after[0]["time_s"] - change_time if first_correct else None
    false_commits = sum(event["selected_delay"] != event["true_delay"] for event in switches)
    metrics = {
        "type": "summary",
        "status": "finished",
        "case": case,
        "mode": "calibration" if training else mode,
        "seed": seed,
        "samples": steps,
        "probe_ticks": probe_ticks,
        "baseline_c": baseline,
        "peak_c": max(temperatures),
        "tracking_mae_c": None if training else float(np.mean(tracking[TEST_STEP:])),
        "tracking_mae_first_15s_c": None
        if training
        else float(np.mean(tracking[TEST_STEP : TEST_STEP + 30])),
        "p99_sample_s": float(np.percentile(intervals, 99)),
        "overruns": sum(interval > SAMPLE_S * 1.5 for interval in intervals),
        "control_p99_us": float(np.percentile(timing, 99)),
        "worker_cpu_s": sum(delivered),
        "switches": switches,
        "structural_change": change,
        "first_correct": first_correct,
        "detection_s": detection,
        "one_shot": detection is not None and detection <= ONE_SHOT_LIMIT_S and false_commits == 0,
        "false_commits": false_commits,
    }
    sink(metrics)
    return metrics


def thermal_report(paths: list[Path], output: Path) -> dict:
    trials = []
    all_ticks = []
    for path in dict.fromkeys(path.resolve() for path in paths):
        with path.open() as handle:
            records = [json.loads(line) for line in handle]
        metadata = next((record for record in records if record["type"] == "run"), {})
        samples = [record for record in records if record["type"] == "sample"]
        summary = next((record for record in reversed(records) if record["type"] == "summary"), {})
        if metadata and metadata.get("source") != "thermal":
            raise ValueError(f"Expected a thermal experiment trace at {path}")
        if summary.get("status") == "finished" and summary["samples"] != len(samples):
            raise ValueError(f"Incomplete thermal sample history at {path}")
        all_ticks.extend(sample["control_us"] for sample in samples)
        trials.append({**metadata, **summary, "path": str(path), "observations": len(samples)})

    groups = {}
    for trial in trials:
        if trial.get("case") and trial.get("mode") != "calibration":
            key = trial["case"], trial.get("probe_ticks", 4), trial["mode"]
            groups.setdefault(key, []).append(trial)

    aggregate = []
    for (case, probe_ticks, mode), group in sorted(groups.items()):
        finished = [trial for trial in group if trial.get("status") == "finished"]
        detections = [trial["detection_s"] for trial in finished if trial.get("detection_s") is not None]
        aggregate.append(
            {
                "case": case,
                "probe_ticks": probe_ticks,
                "mode": mode,
                "attempts": len(group),
                "completed": len(finished),
                "one_shots": sum(trial.get("one_shot", False) for trial in finished),
                "false_commits": sum(trial["false_commits"] for trial in finished),
                "mean_mae_c": float(np.mean([trial["tracking_mae_c"] for trial in finished]))
                if finished
                else None,
                "median_detection_s": float(np.median(detections)) if detections else None,
                "sample_overruns": sum(trial["overruns"] for trial in finished),
            }
        )
    result = {
        "groups": aggregate,
        "trials": trials,
        "all_control_p99_us": float(np.percentile(all_ticks, 99)) if all_ticks else None,
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    lines = [
        "# Live thermal trials",
        "",
        "| Case | Probe ticks | Method | Completed | Timely first commits | Incorrect commits | Mean error (°C) |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: |",
    ]
    for group in aggregate:
        error = "—" if group["mean_mae_c"] is None else f"{group['mean_mae_c']:.3f}"
        lines.append(
            f"| {group['case']} | {group['probe_ticks']} | {group['mode']} | "
            f"{group['completed']}/{group['attempts']} | {group['one_shots']} | "
            f"{group['false_commits']} | {error} |"
        )
    (output / "summary.md").write_text("\n".join(lines) + "\n")
    return result
