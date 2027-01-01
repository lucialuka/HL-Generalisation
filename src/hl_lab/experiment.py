"""Deterministic paired trials and the paced supervisor used by live runs."""

from collections import deque
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from time import perf_counter_ns, sleep

import numpy as np

from .control import SOFT_LIMIT, TRIP_LIMIT, Controller, Plan
from .identifier import MIN_STEPS, Identification, Snapshot
from .memory import Archive, Experience
from .model import DT, MAX_DELAY, Structure, Vector
from .plant import EPISODE_STEPS, Scenario, SimulatedPlant, reference
from .supervisor import EVERY, Assessment, Decision, Gate, assess, portfolio

DEADLINE_US = int(DT * 1_000_000)
SELECTION_HORIZON = 2.4
RECOVERY_BAND = 0.085
RECOVERY_DWELL = 25
RECORD_EVERY = 2
Sink = Callable[[dict], None]


def probes(seed: int, steps: int, channels: int, quiet: bool = False) -> Vector:
    if quiet:
        return np.zeros((steps, channels))
    rng = np.random.default_rng(seed ^ 0x3BC88)
    pulses = rng.choice([-0.095, 0.095], size=((steps + 2) // 3, channels))
    return np.repeat(pulses, 3, axis=0)[:steps]


@dataclass(frozen=True)
class Tick:
    command: Vector
    decision: Decision
    control_us: float
    supervisor_us: float


class Session:
    def __init__(
        self,
        law: str,
        channels: int,
        mode: str,
        archive: Archive,
        extra: tuple[Structure, ...] = (),
        paced: bool = False,
        activation_ticks: int = 0,
    ):
        self.controller = Controller(Plan.initial(law, channels))
        self.gate = Gate(activation_ticks)
        self.mode = mode
        self.archive = archive
        self.candidates = portfolio(law, channels, mode, archive, extra)
        self.states: deque[Vector] = deque(maxlen=MIN_STEPS + 1)
        self.commands: deque[Vector] = deque(maxlen=MIN_STEPS)
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="identifier") if paced else None
        self.future: Future[tuple[Assessment, float]] | None = None
        self.submitted = 0
        self.skipped = 0
        self.expired = 0

    def close(self) -> None:
        if self.pool:
            self.pool.shutdown(wait=True, cancel_futures=True)

    def record_realized(self, command: Vector) -> None:
        # Some plants quantize or allocate actuator authority after the local PI.
        # Identification and delay prediction need the delivered input contract.
        controller = self.controller
        correction = command - controller.command
        controller.integral = np.clip(controller.integral + 9.0 * DT * correction, -0.75, 0.75)
        controller.command = command
        controller.history[(controller.ticks - 1) % MAX_DELAY] = command
        self.commands[-1] = command

    def _estimate(self, snapshot: Snapshot, plan: Plan) -> tuple[Assessment, float]:
        start = perf_counter_ns()
        result = assess(snapshot, plan, self.candidates, self.archive, self.mode)
        return result, (perf_counter_ns() - start) / 1000

    def tick(self, k: int, y: Vector, preview: Vector, probe: Vector) -> Tick:
        self.states.append(y)
        supervisor_us = 0.0
        decision = Decision(
            self.gate.decision.state,
            self.gate.decision.residual,
            self.gate.decision.alternative,
            self.gate.decision.excitation,
            self.gate.decision.candidate,
        )
        if self.future and self.future.done():
            result, supervisor_us = self.future.result()
            if k - self.submitted <= 2 * EVERY:
                tracking_error = float(np.mean(np.abs(y - preview[0])))
                decision = self.gate.update(k, self.controller, result, tracking_error)
            else:
                self.expired += 1
            self.future = None

        in_range = np.isfinite(y).all() and np.max(y) < TRIP_LIMIT and np.min(y) >= -0.035
        if (
            self.mode not in ("fixed", "oracle")
            and k >= MIN_STEPS
            and k % EVERY == 0
            and in_range
            and not self.controller.trip
        ):
            if self.future:
                self.skipped += 1
            else:
                snapshot = Snapshot(np.asarray(self.states), np.asarray(self.commands))
                if self.pool:
                    self.future = self.pool.submit(self._estimate, snapshot, self.controller.plan)
                    self.submitted = k
                else:
                    result, supervisor_us = self._estimate(snapshot, self.controller.plan)
                    tracking_error = float(np.mean(np.abs(y - preview[0])))
                    decision = self.gate.update(k, self.controller, result, tracking_error)
        started = perf_counter_ns()
        command = self.controller.act(y, preview, probe)
        control_us = (perf_counter_ns() - started) / 1000
        self.commands.append(command)
        if self.controller.trip:
            decision = Decision("interlock", event="interlock" if decision.state != "interlock" else None)
            self.gate.decision = decision
        return Tick(command, decision, control_us, supervisor_us)


@dataclass
class Trial:
    metrics: dict
    experience: Experience | None
    events: list[dict]


def frame(
    k: int,
    y: Vector,
    target: Vector,
    tick: Tick,
    session: Session,
    settle_us: float,
    phase: str,
    truth: str | None = None,
) -> dict:
    theta = session.controller.plan.coefficients
    decision = tick.decision
    return {
        "step": k,
        "time": k * DT,
        "observed": y.tolist(),
        "target": target.tolist(),
        "command": tick.command.tolist(),
        "controller": session.controller.plan.structure.name,
        "truth": truth,
        "state": decision.state,
        "event": decision.event,
        "phase": phase,
        "residual": decision.residual,
        "alternative": decision.alternative,
        "excitation": decision.excitation,
        "candidate": decision.candidate,
        "parameters": np.median(theta, axis=0).tolist(),
        "control_us": tick.control_us,
        "supervisor_us": tick.supervisor_us,
        "cycle_us": settle_us,
        "guarded": session.controller.guarded,
        "limited": session.controller.limited,
    }


def _recovery(errors: list[float]) -> float | None:
    consecutive = 0
    for index, error in enumerate(errors):
        consecutive = consecutive + 1 if error <= RECOVERY_BAND else 0
        if consecutive >= RECOVERY_DWELL:
            return (index + 1 - RECOVERY_DWELL) * DT
    return None


def simulate(
    scenario: Scenario,
    mode: str,
    seed: int,
    archive: Archive | None = None,
    *,
    extra: tuple[Structure, ...] = (),
    sink: Sink | None = None,
    pace: float = 0.0,
    phase: str = "testing",
    substeps: int = 2,
    collect: bool = False,
    record_every: int = RECORD_EVERY,
    activation_lag: float = 0.0,
) -> Trial:
    archive = archive if archive is not None else Archive()
    plant = SimulatedPlant(scenario, seed, substeps)
    session = Session(
        scenario.law,
        scenario.channels,
        mode,
        archive,
        extra,
        paced=pace > 0,
        activation_ticks=round(activation_lag / DT),
    )
    probe = probes(seed, EPISODE_STEPS, scenario.channels, scenario.quiet)
    targets = np.asarray(
        [reference(k * DT, scenario.channels, scenario.quiet) for k in range(EPISODE_STEPS + MAX_DELAY + 1)]
    )
    started = perf_counter_ns()
    trips = soft = limited = guarded = misses = pace_misses = 0
    timings, cycles, supervision, errors, energy, variation, events = [], [], [], [], [], [], []
    previous = np.zeros(scenario.channels)
    correct_after = first_after = None
    return_step = plant.event_step + scenario.return_after if scenario.return_after is not None else None
    corrected_return = None
    false_switches = 0
    try:
        for k in range(EPISODE_STEPS):
            cycle_start = perf_counter_ns()
            y = plant.measure()
            target = targets[k]
            truth = scenario.structure_at(k, plant.event_step)
            if mode == "oracle":
                theta = plant.coefficients[:, : truth.size].copy()
                # An oracle knows loss of authority. Use the common guard with its healthy calibration.
                if np.all(theta[:, 1] >= 0.30):
                    if truth != session.controller.plan.structure or k % EVERY == 0:
                        session.controller.install(Plan(truth, theta))
                else:
                    session.controller.set_guarded(True)
            tick = session.tick(k, y, targets[k : k + MAX_DELAY + 2], probe[k])
            error = float(np.mean(np.abs(plant.y - target)))
            trips += int(session.controller.trip)
            soft += int(np.any(plant.y > SOFT_LIMIT))
            limited += int(session.controller.limited)
            guarded += int(session.controller.guarded)
            energy.append(float(np.mean(np.square(tick.command))))
            variation.append(float(np.mean(np.abs(tick.command - previous))))
            previous = tick.command
            errors.append(error)
            actual = session.controller.plan.structure
            if tick.decision.event:
                events.append({"step": k, "event": tick.decision.event, "controller": actual.name})
                if tick.decision.event == "phase-switch":
                    false_switches += int(actual != truth)
                    if k >= plant.event_step and (return_step is None or k < return_step):
                        first_after = first_after or (k, actual)
            if (
                scenario.has_phase
                and truth == scenario.final_structure
                and actual == truth
                and correct_after is None
            ):
                correct_after = k
            if return_step is not None and k >= return_step and actual == truth and corrected_return is None:
                corrected_return = k
            plant.advance(tick.command)
            cycle_us = (perf_counter_ns() - cycle_start) / 1000
            cycles.append(cycle_us)
            timings.append(tick.control_us)
            if tick.supervisor_us:
                supervision.append(tick.supervisor_us)
            misses += int(cycle_us > DEADLINE_US)
            is_intervention = (k == plant.event_step and scenario.change != "none") or k == return_step
            if is_intervention:
                events.append({"step": k, "event": "intervention", "controller": actual.name})
            if sink and (
                k % record_every == 0 or tick.decision.event or is_intervention or k == EPISODE_STEPS - 1
            ):
                message = frame(k, y, target, tick, session, cycle_us, phase, truth.name)
                if is_intervention:
                    message["intervention"] = True
                sink(message)
            if pace:
                period_ns = int(DT / pace * 1e9)
                remaining = started + (k + 1) * period_ns - perf_counter_ns()
                pace_misses += int(remaining <= 0)
                if remaining > 0:
                    sleep(remaining / 1e9)

        post = errors[plant.event_step :]
        recovery = _recovery(post)
        detect = None if correct_after is None else (correct_after - plant.event_step) * DT
        first_correct = first_after is not None and first_after[1] == scenario.final_structure
        if mode == "oracle":
            first_correct = scenario.has_phase and correct_after is not None
        one_shot = bool(
            scenario.has_phase
            and first_correct
            and detect is not None
            and detect <= SELECTION_HORIZON
            and recovery is not None
            and recovery <= SELECTION_HORIZON
            and not (trips or soft or false_switches)
        )
        metrics = {
            "scenario": scenario.name,
            "split": scenario.split,
            "mode": mode,
            "seed": seed,
            "channels": scenario.channels,
            "event_step": plant.event_step if scenario.change != "none" else None,
            "phase": scenario.has_phase,
            "truth": scenario.final_structure.name,
            "mae": float(np.mean(errors)),
            "post_mae": float(np.mean(post)),
            "event_iae_2s": float(sum(post[:100]) * DT),
            "recovery_s": recovery,
            "detection_s": detect,
            "one_shot": one_shot,
            "return_step": return_step,
            "return_s": None
            if corrected_return is None or correct_after is None
            else (corrected_return - return_step) * DT,
            "first_selection_correct": first_correct,
            "phase_switches": sum(event["event"] == "phase-switch" for event in events),
            "false_switches": false_switches,
            "abstentions": sum(event["event"] == "abstain" for event in events),
            "guarded_ticks": guarded,
            "trip_ticks": trips,
            "soft_limit_ticks": soft,
            "limited_ticks": limited,
            "effort": float(np.mean(energy)),
            "total_variation": float(sum(variation)),
            "control_p50_us": float(np.median(timings)),
            "control_p99_us": float(np.quantile(timings, 0.99)),
            "cycle_p99_us": float(np.quantile(cycles, 0.99)),
            "cycle_max_us": max(cycles),
            "supervisor_p99_us": float(np.quantile(supervision, 0.99)) if supervision else None,
            "cycle_misses": misses,
            "pace_misses": pace_misses,
            "supervisor_skipped": session.skipped,
            "supervisor_expired": session.expired,
            "structures": len(session.candidates),
            "activation_lag_s": activation_lag,
        }

        experience = None
        if collect:
            # Lab training labels the intervention. Coefficients always come from sensor data.
            final_states = np.vstack((np.asarray(session.states)[1:], plant.measure()))
            labeled = Identification(Snapshot(final_states, np.asarray(session.commands)), scenario.law).fit(
                scenario.final_structure
            )
            if labeled.gain_ok:
                experience = Experience.from_fit(labeled, f"{scenario.name}/{seed}")
        return Trial(metrics, experience, events)
    finally:
        session.close()
