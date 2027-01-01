"""Causal diagnostic replay of Workneh and Raptis' measured three-tank trials."""

import base64
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from xml.etree import ElementTree as XML
from zipfile import ZipFile

import numpy as np

from .model import Vector

REVISION = "57557ea940bdc379fc0a5052a04c91ce1c9f86cd"
REPOSITORY = "https://github.com/iraptis/Liquid-Level-Control-System-Fault-Diagnosis-Data"
API = (
    "https://api.github.com/repos/iraptis/Liquid-Level-Control-System-Fault-Diagnosis-Data/contents/DataSet1"
)
CASES = (("", (1,)), ("2_", (2,)), ("3_", (1, 2)))
HEIGHT_SCALE = np.array([0.2849, 0.2866, 0.2806])
HEIGHT_OFFSET = np.array([0.0547, 0.0608, 0.0654])
TANK_HEIGHT_M = 0.5588
SPAN = 4
TRAIN = 18
VALIDATION = 12
CHECK_EVERY = 2
MASKS = tuple(product((False, True), repeat=2))
FEATURES = ("link 1–2", "link 2–3", "pump 1", "pump 3", "leak 1", "leak 2")
CUT_WINDOW = 6
CUT_COLUMNS = ((0, 2, 4), (0, 1, 5))


def _file_names() -> list[str]:
    return [
        prefix + name
        for prefix, leaks in CASES
        for name in [
            *(f"pressure_sensor_tank{i}.xlsx" for i in (1, 2, 3)),
            *(f"PWM_duty_tank{i}.xlsx" for i in (1, 3)),
            *(f"pulses_counted_out_to_tank{i}.csv" for i in (1, 3)),
            *(f"pulses_counted_leakage_tank{i}.xlsx" for i in leaks),
        ]
    ]


def download(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)

    def fetch(name: str) -> None:
        path = directory / name
        if path.exists():
            return
        with urlopen(f"{API}/{name}?ref={REVISION}", timeout=20) as response:
            data = json.load(response)
        raw = base64.b64decode(data["content"])
        signature = b"PK" if path.suffix == ".xlsx" else b"system timestamp"
        if data.get("encoding") != "base64" or not raw.startswith(signature):
            raise ValueError(f"unexpected data format for {name}")
        temporary = path.with_suffix(".tmp")
        temporary.write_bytes(raw)
        temporary.replace(path)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch, _file_names()))


def read_channel(path: Path, column: str) -> tuple[np.ndarray, Vector]:
    # These published files use the strict OOXML namespace and a single sheet.
    with ZipFile(path) as workbook:
        sheet = XML.fromstring(workbook.read("xl/worksheets/sheet1.xml"))
    timestamps, values = [], []
    for row in sheet.findall("{*}sheetData/{*}row"):
        cells = {
            cell.attrib["r"].rstrip("0123456789"): float(cell.findtext("{*}v"))
            for cell in row
            if "t" not in cell.attrib and cell.findtext("{*}v") is not None
        }
        if not {"A", "B", "C", column} <= cells.keys():
            continue
        timestamps.append(int(cells["A"] * 3600 + cells["B"] * 60 + cells["C"]))
        values.append(cells[column])
    if len(timestamps) < 80 or np.any(np.diff(timestamps) != 1) or not np.isfinite(values).all():
        raise ValueError(f"invalid one-second samples in {path.name}")
    return np.asarray(timestamps), np.asarray(values)


@dataclass(frozen=True)
class Recording:
    height: Vector
    pump: Vector
    labels: np.ndarray
    onsets: tuple[tuple[int, int], ...]

    @classmethod
    def read(cls, directory: Path, prefix: str, leaks: tuple[int, ...]) -> "Recording":
        clock = None

        def read(name: str, column: str) -> Vector:
            nonlocal clock
            ticks, signal = read_channel(directory / (prefix + name + ".xlsx"), column)
            if clock is not None and not np.array_equal(ticks, clock):
                raise ValueError(f"unaligned sensor clock in {prefix}{name}")
            clock = ticks
            return signal

        pressure = np.column_stack([read(f"pressure_sensor_tank{i}", "K") for i in (1, 2, 3)])
        duty = np.column_stack([read(f"PWM_duty_tank{i}", "E") for i in (1, 3)])
        labels = np.zeros((len(pressure), 2), dtype=bool)
        onsets = []
        for tank in leaks:
            pulses = read(f"pulses_counted_leakage_tank{tank}", "F")
            indices = np.flatnonzero(np.diff(pulses) > 0)
            if not len(indices) or np.any(np.diff(pulses) < 0):
                raise ValueError(f"invalid cumulative leak pulse counter in {prefix}tank {tank}")
            first = int(indices[0] + 1)
            labels[first:, tank - 1] = True
            onsets.append((tank, first))
        return cls(
            pressure * HEIGHT_SCALE + HEIGHT_OFFSET,
            np.clip((duty - 0.01) / 0.98, 0, 1),
            labels,
            tuple(sorted(onsets, key=lambda event: event[1])),
        )

    def design(self, pumps: Vector | None = None) -> Vector:
        h = self.height[:-1]
        delta = h[:, 1:2] - h[:, [0, 2]]
        transfer = np.sign(delta) * np.sqrt(np.abs(delta))
        x = np.zeros((len(h), 3, 6))
        x[:, 0, 0], x[:, 1, 0] = transfer[:, 0], -transfer[:, 0]
        x[:, 2, 1], x[:, 1, 1] = transfer[:, 1], -transfer[:, 1]
        x[:, 0, 2], x[:, 2, 3] = (self.pump[:-1] if pumps is None else pumps).T
        x[:, 0, 4], x[:, 1, 5] = -np.sqrt(np.maximum(h[:, :2], 0)).T
        return x


def _sum_windows(values: Vector, span: int = SPAN) -> Vector:
    starts = np.arange(len(values) - span + 1)
    return sum(values[starts + i] for i in range(span))


def calibrate(
    records: list[Recording],
    designs: list[Vector] | None = None,
    span: int = SPAN,
) -> tuple[Vector, float]:
    regression, target = [], []
    models = [recording.design() for recording in records] if designs is None else designs
    for recording, model in zip(records, models, strict=True):
        design = model.copy()
        design[:, :, 4:] *= recording.labels[:-1, None, :]
        regression.append(_sum_windows(design, span).reshape(-1, len(FEATURES)))
        target.append((recording.height[span:] - recording.height[:-span]).ravel())
    design, increments = np.concatenate(regression), np.concatenate(target)
    coefficients = np.maximum(np.linalg.lstsq(design, increments, rcond=None)[0], 0.0)
    errors = (increments - design @ coefficients).reshape(-1, 3)
    floor = max(0.003, float(np.quantile(np.sqrt(np.mean(errors**2, axis=1)), 0.75)))
    return coefficients, floor


def _fit(x: Vector, y: Vector, prior: Vector, mask: tuple[bool, bool], mode: str) -> Vector:
    theta = prior.copy()
    theta[4:] *= mask
    fitted = np.r_[np.ones(4, dtype=bool), mask if mode == "untrained-leaks" else (False, False)]
    design = x[:, :, fitted].reshape(-1, int(fitted.sum()))
    target = y.ravel() - (x[:, :, ~fitted] @ theta[~fitted]).ravel()
    ridge = 0.15
    fitted_guess = theta[fitted]
    if mode == "untrained-leaks":
        fitted_guess[4:] = 0
    gram = design.T @ design + ridge * np.eye(len(fitted_guess))
    theta[fitted] = np.clip(np.linalg.solve(gram, design.T @ target + ridge * fitted_guess), 0, 0.05)
    return theta


def diagnose(recording: Recording, archive: Vector, floor: float, mode: str) -> tuple[dict, list[dict]]:
    design = recording.design()
    aggregated = _sum_windows(design)
    increments = recording.height[SPAN:] - recording.height[:-SPAN]
    incumbent = MASKS[0]
    theta = archive.copy()
    theta[4:] = 0
    events, frames = [], []
    pending = None
    residual, alternative = None, None
    for k, x in enumerate(design):
        event = None
        if k >= TRAIN + VALIDATION + 2 * SPAN and k % CHECK_EVERY == 0:
            end = k - SPAN + 1
            val_start = end - VALIDATION
            train_end = val_start - SPAN
            a = aggregated[train_end - TRAIN : train_end]
            b = increments[train_end - TRAIN : train_end]
            validation = aggregated[val_start:end]
            observed = increments[val_start:end]
            results = {}
            masks = (MASKS[0],) if mode == "parameter" else MASKS
            if mode == "episode":
                masks = tuple(mask for mask in MASKS if sum(mask) < 2)
            for mask in masks:
                proposal = _fit(a, b, archive, mask, mode)
                errors = observed - validation @ proposal
                folds = (errors[:4], errors[-4:])
                parts = tuple(float(np.sqrt(np.mean(fold**2))) for fold in folds)
                score = float(np.sqrt(np.mean(errors**2))) + 0.00045 * sum(mask)
                results[mask] = (score, parts, proposal)
            current = results[incumbent]
            best = min(results, key=lambda mask: results[mask][0])
            choice = results[best]
            residual, alternative = current[0], choice[0]
            theta = current[2]
            evidence = (
                best != incumbent
                and residual >= floor
                and all(old - new > max(0.00065, 0.18 * old) for old, new in zip(current[1], choice[1]))
            )
            if evidence and best == pending:
                incumbent, theta, pending = best, choice[2], None
                event = "phase-switch"
                events.append(
                    {"sample_s": k, "selected": [i + 1 for i, active in enumerate(incumbent) if active]}
                )
            else:
                pending = best if evidence else None

        prediction = recording.height[k] + x @ theta
        errors = recording.height[k + 1] - prediction
        frames.append(
            {
                "step": k + 1,
                "time": float(k + 1),
                "observed_m": recording.height[k + 1].tolist(),
                "predicted_m": prediction.tolist(),
                "error_m": errors.tolist(),
                "event": event,
                "selected": [i + 1 for i, active in enumerate(incumbent) if active],
                "residual_m": residual,
                "alternative_m": alternative,
                "coefficients": theta.tolist(),
                "pump": [float(recording.pump[k, 0]), 0.0, float(recording.pump[k, 1])],
            }
        )
    return _scores(recording, mode, frames, events), frames


def _scores(recording: Recording, mode: str, frames: list[dict], events: list[dict]) -> dict:
    mae = float(np.mean([np.abs(row["error_m"]) for row in frames]))
    false_commits = sum(
        set(event["selected"]) != set(np.flatnonzero(recording.labels[event["sample_s"]]) + 1)
        for event in events
    )
    first_selection = []
    for index, (tank, onset) in enumerate(recording.onsets):
        stop = recording.onsets[index + 1][1] if index + 1 < len(recording.onsets) else len(recording.height)
        commit = next((item for item in events if onset <= item["sample_s"] < stop), None)
        correct = bool(commit and set(commit["selected"]) == set(np.flatnonzero(recording.labels[onset]) + 1))
        first_selection.append(
            {
                "tank": tank,
                "onset_s": onset,
                "first_commit_s": commit["sample_s"] if commit else None,
                "correct": correct,
                "latency_s": commit["sample_s"] - onset if correct else None,
            }
        )
    return {
        "mode": mode,
        "mae_m": mae,
        "false_commits": false_commits,
        "switches": events,
        "first_selection": first_selection,
    }


def measured_inflow(directory: Path, prefix: str) -> Vector:
    times, _ = read_channel(directory / f"{prefix}pressure_sensor_tank1.xlsx", "K")
    inputs = []
    for tank in (1, 3):
        with (directory / f"{prefix}pulses_counted_out_to_tank{tank}.csv").open() as handle:
            reader = csv.reader(handle)
            next(reader)
            next(reader)
            rows = [row for row in reader if len(row) > 4 and row[4]]
        measured = {
            int(row[0]) * 3600 + int(row[1]) * 60 + int(row[2]): max(0.0, float(row[4])) for row in rows
        }
        try:
            inputs.append([measured[tick] for tick in times])
        except KeyError as exc:
            raise ValueError(f"missing pump flow timestamp for tank {tank}") from exc
    # Scale the pulse counts for conditioning. The fitted coefficients remain empirical.
    return np.asarray(inputs).T / 1500


def diagnose_flow(recording: Recording, inflow: Vector, archive: Vector) -> tuple[dict, list[dict]]:
    historical = recording.design(inflow[1:])
    forecast = recording.design(inflow[:-1])
    steps = np.diff(recording.height, axis=0)
    nominal = historical[:, :, :4] @ archive[:4]
    leak = historical[:, :, 4:] * archive[4:]
    candidates = np.asarray(MASKS, dtype=int)
    expected = nominal[..., None] + leak @ candidates.T
    predictions = forecast @ (archive[:, None] * np.vstack((np.ones((4, len(MASKS))), candidates.T)))
    current, pending, repeats = 0, None, 0
    residual, alternative = None, None
    events, frames = [], []
    for k in range(len(steps)):
        event = None
        if k >= 8:
            errors = steps[k - 8 : k, :, None] - expected[k - 8 : k]
            errors_per_model = np.sqrt(np.mean(errors**2, axis=(0, 1))) + 0.0003 * candidates.sum(axis=1)
            balance = np.abs(errors.sum(axis=1).mean(axis=0))
            best = int(np.argmin(errors_per_model))
            residual, alternative = float(errors_per_model[current]), float(errors_per_model[best])
            supported = (
                best != current
                and residual - alternative > 0.0004
                and balance[current] - balance[best] > 0.0007
            )
            repeats = (repeats + 1 if pending == best else 1) if supported else 0
            pending = best if supported else None
            if repeats == 3:
                current, repeats, pending = best, 0, None
                event = "phase-switch"
                events.append(
                    {"sample_s": k, "selected": [i + 1 for i, active in enumerate(MASKS[current]) if active]}
                )
        prediction = recording.height[k] + predictions[k, :, current]
        theta = archive * np.r_[np.ones(4), candidates[current]]
        frames.append(
            {
                "step": k + 1,
                "time": float(k + 1),
                "observed_m": recording.height[k + 1].tolist(),
                "predicted_m": prediction.tolist(),
                "error_m": (recording.height[k + 1] - prediction).tolist(),
                "event": event,
                "selected": [i + 1 for i, active in enumerate(MASKS[current]) if active],
                "residual_m": residual,
                "alternative_m": alternative,
                "coefficients": theta.tolist(),
                "pump": [float(recording.pump[k, 0]), 0.0, float(recording.pump[k, 1])],
            }
        )
    return _scores(recording, "flow-balance", frames, events), frames


@dataclass(frozen=True)
class LocalBalance:
    coefficients: Vector
    enter: float
    leave: float


def _outlet_rate(
    steps: Vector,
    design: Vector,
    tank: int,
    coefficients: Vector,
) -> Vector:
    columns = CUT_COLUMNS[tank]
    expected = design[:, tank, columns[:-1]] @ coefficients[:-1]
    deficit = _sum_windows(expected - steps[:, tank], CUT_WINDOW)
    head = _sum_windows(-design[:, tank, columns[-1]], CUT_WINDOW)
    return np.divide(deficit, head, out=np.full_like(deficit, np.nan), where=head > 1e-6)


def calibrate_cuts(recordings: list[Recording], designs: list[Vector]) -> tuple[LocalBalance, ...]:
    increments = [np.diff(recording.height, axis=0) for recording in recordings]
    cuts = []
    for tank, columns in enumerate(CUT_COLUMNS):
        calibration = []
        for recording, design in zip(recordings, designs, strict=True):
            local = design[:, tank, columns].copy()
            local[:, -1] *= recording.labels[:-1, tank]
            calibration.append(local)
        target = np.concatenate([change[:, tank] for change in increments])
        coefficients = np.maximum(np.linalg.lstsq(np.vstack(calibration), target, rcond=None)[0], 0)
        healthy = []
        for recording, design, change in zip(recordings, designs, increments, strict=True):
            rates = _outlet_rate(change, design, tank, coefficients)
            if rates.size:
                inactive = _sum_windows(recording.labels[:-1, tank], CUT_WINDOW) == 0
                healthy.extend(rates[inactive & np.isfinite(rates)])
        if not healthy:
            raise ValueError(f"Tank {tank + 1} has no observable healthy calibration windows")
        enter = max(float(np.quantile(healthy, 0.99)), 0.45 * coefficients[-1])
        leave = max(float(np.quantile(healthy, 0.65)), 0.24 * coefficients[-1], 0.0)
        cuts.append(LocalBalance(coefficients, float(enter), float(leave)))
    return tuple(cuts)


def diagnose_cuts(
    recording: Recording,
    inflow: Vector,
    archive: Vector,
    cuts: tuple[LocalBalance, ...],
) -> tuple[dict, list[dict]]:
    steps = np.diff(recording.height, axis=0)
    observed_design = recording.design(inflow[1:])
    forecast_design = recording.design(inflow[:-1])
    outlet_rates = np.asarray(
        [_outlet_rate(steps, observed_design, tank, cut.coefficients) for tank, cut in enumerate(cuts)]
    ).T
    enter = np.array([cut.enter for cut in cuts])
    leave = np.array([cut.leave for cut in cuts])
    active = np.zeros(len(cuts), dtype=bool)
    confirmations = np.zeros(len(cuts), dtype=int)
    events, frames = [], []
    for k, x in enumerate(forecast_design):
        event, rates = None, None
        thresholds = np.where(active, leave, enter)
        if k >= CUT_WINDOW:
            # The first window ending at k concerns intervals [0, k), already observed at k.
            rates = outlet_rates[k - CUT_WINDOW]
            crossing = np.isfinite(rates) & np.where(active, rates <= thresholds, rates >= thresholds)
            confirmations = np.where(crossing, confirmations + 1, 0)
            changed = confirmations >= np.where(active, 4, 2)
            if changed.any():
                active ^= changed
                confirmations[changed] = 0
                event = "phase-switch"
        selected = (np.flatnonzero(active) + 1).tolist()
        if event:
            events.append({"sample_s": k, "selected": selected})
        theta = archive * np.r_[np.ones(4), active]
        prediction = recording.height[k] + x @ theta
        frames.append(
            {
                "step": k + 1,
                "time": float(k + 1),
                "observed_m": recording.height[k + 1].tolist(),
                "predicted_m": prediction.tolist(),
                "error_m": (recording.height[k + 1] - prediction).tolist(),
                "event": event,
                "selected": selected,
                "residual_m": None,
                "alternative_m": None,
                "cut_rates": [float(rate) if np.isfinite(rate) else None for rate in rates]
                if rates is not None
                else None,
                "cut_thresholds": thresholds.tolist(),
                "coefficients": theta.tolist(),
                "pump": [float(recording.pump[k, 0]), 0.0, float(recording.pump[k, 1])],
            }
        )
    return _scores(recording, "local-balance", frames, events), frames


def evaluate_recordings(directory: Path, output: Path) -> dict:
    calibration = [Recording.read(directory, prefix, leaks) for prefix, leaks in CASES[:2]]
    archive, floor = calibrate(calibration)
    held_out = Recording.read(directory, *CASES[2])
    flow_models = [
        recording.design(measured_inflow(directory, prefix)[1:])
        for recording, (prefix, _) in zip(calibration, CASES[:2], strict=True)
    ]
    flow_archive, _ = calibrate(calibration, flow_models, span=1)
    cuts = calibrate_cuts(calibration, flow_models)
    measured = measured_inflow(directory, CASES[2][0])
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as staging:
        results = _save_replay(Path(staging), held_out, archive, floor, flow_archive, measured, cuts)
        for path in Path(staging).iterdir():
            if path.name != "report.json":
                path.replace(output / path.name)
        (Path(staging) / "report.json").replace(output / "report.json")
    return results


def _save_replay(
    output: Path,
    held_out: Recording,
    archive: Vector,
    floor: float,
    flow_archive: Vector,
    measured: Vector,
    cuts: tuple[LocalBalance, ...],
) -> dict:
    methods = []
    for mode in ("parameter", "episode", "untrained-leaks", "composed", "flow-balance", "local-balance"):
        if mode == "local-balance":
            metrics, trace = diagnose_cuts(held_out, measured, flow_archive, cuts)
        elif mode == "flow-balance":
            metrics, trace = diagnose_flow(held_out, measured, flow_archive)
        else:
            metrics, trace = diagnose(held_out, archive, floor, mode)
        methods.append(metrics)
        with (output / f"{mode}.jsonl").open("w") as handle:
            metadata = {
                "type": "run",
                "status": "running",
                "source": "recording",
                "phase": "testing",
                "scenario": "Recorded three-tank leak experiment",
                "law": "sqrt",
                "mode": mode,
                "dataset": REPOSITORY,
                "revision": REVISION,
                "archive_records": len(CASES) - 1,
            }
            handle.write(json.dumps(metadata) + "\n")
            onsets = {second for _, second in held_out.onsets}
            for entry in trace:
                leaks = ", ".join(map(str, entry["selected"]))
                residual, alternative = entry["residual_m"], entry["alternative_m"]
                row = {
                    "type": "sample",
                    **entry,
                    "observed": [value / TANK_HEIGHT_M for value in entry["observed_m"]],
                    "target": [value / TANK_HEIGHT_M for value in entry["predicted_m"]],
                    "command": entry["pump"],
                    "control_us": None,
                    "event_time": entry["time"] - 1 if entry["event"] else None,
                    "controller": f"Leak {'tanks' if len(entry['selected']) > 1 else 'tank'} {leaks}"
                    if leaks
                    else "No leak selected",
                    "intervention": entry["step"] in onsets,
                    "state": "diagnostic replay",
                    "guarded": False,
                    "residual": None if residual is None else residual / TANK_HEIGHT_M,
                    "alternative": None if alternative is None else alternative / TANK_HEIGHT_M,
                    "parameters": [entry["coefficients"][item] for item in (2, 4, 5)],
                }
                handle.write(json.dumps(row, allow_nan=False) + "\n")
            end = {
                "type": "summary",
                "status": "finished",
                **metrics,
                "mae": metrics["mae_m"] / TANK_HEIGHT_M,
            }
            handle.write(json.dumps(end, allow_nan=False) + "\n")
    results = {
        "source": REPOSITORY,
        "revision": REVISION,
        "sampling_interval_s": 1,
        "calibration_runs": 2,
        "held_out_samples": len(held_out.height),
        "coefficients": dict(zip(FEATURES, archive.tolist())),
        "exploratory_flow_coefficients": dict(zip(FEATURES, flow_archive.tolist())),
        "exploratory_local_balances": [
            {"tank": i + 1, "coefficients": cut.coefficients.tolist(), "enter": cut.enter, "leave": cut.leave}
            for i, cut in enumerate(cuts)
        ],
        "residual_floor_m": floor,
        "methods": methods,
    }
    (output / "report.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    return results
