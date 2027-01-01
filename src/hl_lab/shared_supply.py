"""A heterogeneous control experiment with a shared actuator supply."""

from dataclasses import dataclass, field
from time import perf_counter_ns, sleep

import numpy as np

from .control import SOFT_LIMIT
from .experiment import (
    DEADLINE_US,
    SELECTION_HORIZON,
    Session,
    Sink,
    _recovery,
    frame,
    probes,
)
from .memory import Archive
from .model import DT, MAX_DELAY, Vector
from .plant import EPISODE_STEPS, SCENARIOS, SimulatedPlant, reference

ZONE_SCENARIOS = ("rc-composed", "tank-composed", "rc-impulse")
SUPPLY_MODES = ("fixed", "parameter", "composed", "requested-input")


def allocate(requested: list[Vector], capacity: float) -> tuple[list[Vector], float]:
    demand = sum(float(np.sum(zone)) for zone in requested)
    ratio = min(1.0, float(capacity) / demand) if demand > 0 else 1.0
    return [zone * ratio for zone in requested], ratio


@dataclass
class Zone:
    label: str
    plant: SimulatedPlant
    session: Session
    stimulus: Vector
    targets: Vector
    errors: list[float] = field(default_factory=list)
    events: list[dict] = field(default_factory=list)
    soft_limit_ticks: int = 0
    trip_ticks: int = 0

    @classmethod
    def create(cls, label: str, seed: int, mode: str, archive: Archive, pace: float) -> "Zone":
        scenario = SCENARIOS[label]
        return cls(
            label,
            SimulatedPlant(scenario, seed),
            Session(scenario.law, scenario.channels, mode, archive, paced=pace > 0),
            probes(seed, EPISODE_STEPS, scenario.channels),
            np.asarray([reference(k * DT, scenario.channels) for k in range(EPISODE_STEPS + MAX_DELAY + 1)]),
        )

    def score(self) -> dict:
        first = self.plant.event_step
        phase = self.plant.scenario.has_phase
        latest = self.plant.scenario.final_structure.name
        commits = [event for event in self.events if event["event"] == "phase-switch"]
        incorrect = sum(event["controller"] != event["truth"] for event in commits)
        after = [event for event in commits if event["step"] >= first]
        detection = (after[0]["step"] - first) * DT if after and after[0]["controller"] == latest else None
        recovery = _recovery(self.errors[first:])
        return {
            "scenario": self.label,
            "phase": phase,
            "post_mae": float(np.mean(self.errors[first:])),
            "detection_s": detection if phase else None,
            "recovery_s": recovery,
            "false_switches": incorrect,
            "one_shot": bool(
                phase
                and detection is not None
                and detection <= SELECTION_HORIZON
                and recovery is not None
                and recovery <= SELECTION_HORIZON
                and not (incorrect or self.soft_limit_ticks or self.trip_ticks)
            ),
            "soft_limit_ticks": self.soft_limit_ticks,
            "trip_ticks": self.trip_ticks,
        }


def run_network(
    mode: str,
    seed: int,
    archive: Archive,
    sink: Sink | None = None,
    pace: float = 0.0,
) -> dict:
    local_mode = "composed" if mode == "requested-input" else mode
    zones = [
        Zone.create(label, seed + 97 * i, local_mode, archive, pace) for i, label in enumerate(ZONE_SCENARIOS)
    ]
    start = perf_counter_ns()
    channels = sum(zone.plant.scenario.channels for zone in zones)
    limits, timing, cycle, ratios = [], [], [], []
    try:
        for k in range(EPISODE_STEPS):
            tick_started = perf_counter_ns()
            observations = [zone.plant.measure() for zone in zones]
            ticks = [
                zone.session.tick(k, y, zone.targets[k : k + MAX_DELAY + 2], zone.stimulus[k])
                for zone, y in zip(zones, observations)
            ]
            # A shared regulated supply has a slowly changing aggregate duty budget.
            budget = float(channels * (0.47 + 0.035 * np.sin(1.13 * k * DT)))
            commands, ratio = allocate([tick.command for tick in ticks], budget)
            latest = []
            publish = sink is not None and (
                k % 2 == 0
                or k == EPISODE_STEPS - 1
                or any(zone.plant.event_step == k or tick.decision.event for zone, tick in zip(zones, ticks))
            )
            for zone, y, tick, command in zip(zones, observations, ticks, commands):
                if mode != "requested-input":
                    zone.session.record_realized(command)
                event_step = zone.plant.event_step
                truth = zone.plant.scenario.structure_at(k, event_step)
                zone.errors.append(float(np.mean(np.abs(zone.plant.y - zone.targets[k]))))
                zone.soft_limit_ticks += int(np.any(zone.plant.y > SOFT_LIMIT))
                zone.trip_ticks += int(zone.session.controller.trip)
                if tick.decision.event:
                    zone.events.append(
                        {
                            "step": k,
                            "event": tick.decision.event,
                            "truth": truth.name,
                            "controller": zone.session.controller.plan.structure.name,
                        }
                    )
                if publish:
                    record = frame(
                        k, y, zone.targets[k], tick, zone.session, tick.control_us, "testing", truth.name
                    )
                    record.update(
                        {
                            "label": zone.label,
                            "law": truth.law,
                            "command": command.tolist(),
                            "intervention": k == event_step,
                        }
                    )
                    latest.append(record)
                zone.plant.advance(command)
            ratios.append(ratio)
            limits.append(budget)
            timing.append(sum(tick.control_us for tick in ticks))
            cycle.append((perf_counter_ns() - tick_started) / 1000)
            if sink and publish:
                first = latest[0]
                sink(
                    {
                        **first,
                        "zones": latest,
                        "cycle_us": cycle[-1],
                        "control_us": timing[-1],
                        "supply_capacity": budget,
                        "supply_ratio": ratio,
                        "observed": [value for row in latest for value in row["observed"]],
                        "command": [value for row in latest for value in row["command"]],
                        "target": [value for row in latest for value in row["target"]],
                        "intervention": any(row.get("intervention") for row in latest),
                    }
                )
            if pace:
                remaining = start + int((k + 1) * DT / pace * 1e9) - perf_counter_ns()
                if remaining > 0:
                    sleep(remaining / 1e9)
    finally:
        for zone in zones:
            zone.session.close()
    scores = [zone.score() for zone in zones]
    return {
        "mode": mode,
        "seed": seed,
        "zones": scores,
        "mae": float(np.mean([zone.errors for zone in zones])),
        "control_p99_us": float(np.quantile(timing, 0.99)),
        "cycle_p99_us": float(np.quantile(cycle, 0.99)),
        "cycle_misses": sum(elapsed > DEADLINE_US for elapsed in cycle),
        "limited_ticks": sum(ratio < 1 for ratio in ratios),
        "lowest_supply_ratio": min(ratios),
        "minimum_capacity": min(limits),
    }
