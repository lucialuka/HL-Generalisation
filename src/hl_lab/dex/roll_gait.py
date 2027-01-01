"""Finger gait that rolls the retained pen about its own shaft.

The unmodified ADROIT pen locks against end-over-end yaw once it rests on the
palm: torsional friction holds the heading. Shaft rotation is different. A
cradle that keeps the barrel on the finger pads can roll the pen, provided the
driving finger returns without dragging the barrel backward and the unload is
deepened when the recent roll rate falls.

The wrist stays at the cradle target. Every counted turn is produced by the
little-finger stroke. The return and reseat are 0.07 s: a 0.10 s return left
the pad loaded long enough to drag the clip backward and cut directedness to
about 0.66.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .heuristic import HeuristicConfig, decide
from .plant import HandPlant
from .roll import RollRecorder, audit_roll

#: Palm rolled so the pen lies across the finger pads rather than in the palm.
CRADLE = {
    "WRJ0": -0.6,
    "WRJ1": -0.6,
    "THJ4": 0.3,
    "THJ3": 0.6,
    "THJ0": -0.8,
    **{
        f"{digit}{joint}": value
        for digit in ("FF", "MF", "RF", "LF")
        for joint, value in (("J2", 0.45), ("J1", 0.60), ("J0", 0.45))
    },
}


@dataclass
class RollGaitConfig:
    stroke: float = 0.06
    unload: float = 0.16
    maximum_unload: float = 0.28
    maximum_stroke: float = 0.20
    finish_after_turns: float = 1.95
    finish_stroke: float = 0.06
    finish_unload: float = 0.16
    drive_s: float = 0.18
    unload_s: float = 0.08
    back_s: float = 0.07
    seat_s: float = 0.07
    window_cycles: int = 20
    stall_deg: float = 25.0
    target_turns: float = 2.04
    max_cycles: int = 520
    hold_s: float = 1.0
    seed: int = 0


@dataclass
class RollGaitResult:
    audit: dict
    cycles: int
    lost: bool
    adaptations: list[dict] = field(default_factory=list)
    hold_drift_deg: float = 0.0

    def to_dict(self) -> dict:
        return {
            "audit": self.audit,
            "cycles": self.cycles,
            "lost": self.lost,
            "adaptations": self.adaptations,
            "hold_drift_deg": self.hold_drift_deg,
        }


class RollGait:
    def __init__(self, plant: HandPlant, config: RollGaitConfig | None = None) -> None:
        self.plant = plant
        self.config = config or RollGaitConfig()
        self.target = plant.rest_control.copy()

    def cradle(self, seconds: float = 1.4) -> None:
        for name, value in CRADLE.items():
            self.target[self.plant.actuator_of_joint[name]] = value
        start = self.plant.rest_control.copy()
        steps = int(seconds / self.plant.timestep)
        ramp = max(1, int(0.4 / self.plant.timestep))
        for index in range(steps):
            blend = min(1.0, index / ramp)
            self.plant.apply(start + blend * (self.target - start))
            self.plant.step()
        for _ in range(int(0.8 / self.plant.timestep)):
            self.plant.apply(self.target)
            self.plant.step()

    def _hold(self, command: np.ndarray, seconds: float, recorder: RollRecorder) -> None:
        for _ in range(max(1, int(seconds / self.plant.timestep))):
            self.plant.apply(command)
            self.plant.step(observer=recorder)

    def _cycle(self, recorder: RollRecorder, stroke: float, unload: float) -> None:
        plant = self.plant
        drive = self.target.copy()
        drive[plant.actuator_of_joint["LFJ2"]] = float(
            np.clip(self.target[plant.actuator_of_joint["LFJ2"]] - stroke, 0.0, 1.6)
        )
        self._hold(drive, self.config.drive_s, recorder)
        opened = drive.copy()
        opened[plant.actuator_of_joint["LFJ1"]] = max(
            0.0, self.target[plant.actuator_of_joint["LFJ1"]] - unload
        )
        self._hold(opened, self.config.unload_s, recorder)
        back = self.target.copy()
        back[plant.actuator_of_joint["LFJ1"]] = max(
            0.0, self.target[plant.actuator_of_joint["LFJ1"]] - unload
        )
        self._hold(back, self.config.back_s, recorder)
        self._hold(self.target, self.config.seat_s, recorder)

    def retained(self) -> bool:
        pen = self.plant.pen_state()
        return bool(np.linalg.norm(pen.centre) <= 0.09 and pen.planarity >= 0.70)

    def run(self, observer=None) -> RollGaitResult:
        recorder = RollRecorder(self.plant)
        self._halt = False

        def observe(plant) -> None:
            recorder(plant)
            if (
                abs(recorder.roll) >= self.config.target_turns * 2 * np.pi
                and self.retained()
            ):
                self._halt = True
            if observer is not None:
                observer(plant)

        self.cradle()
        # Start the roll record after the cradle has settled.
        recorder = RollRecorder(self.plant)
        stroke = self.config.stroke
        unload = self.config.unload
        window: list[float] = []
        adaptations: list[dict] = []
        lost = False
        cycles = 0
        for cycle in range(self.config.max_cycles):
            before = recorder.roll
            finishing = abs(recorder.roll) >= self.config.finish_after_turns * 2 * np.pi
            if finishing:
                stroke = self.config.finish_stroke
                unload = self.config.finish_unload
            self._cycle_observed(observe, stroke, unload)
            window.append(recorder.roll - before)
            if len(window) > self.config.window_cycles:
                window.pop(0)
            decision = decide(
                roll_turns=recorder.roll / (2 * np.pi),
                window=window,
                stroke=stroke,
                unload=unload,
                config=HeuristicConfig(
                    window_cycles=self.config.window_cycles,
                    stall_rad=float(np.radians(self.config.stall_deg)),
                    maximum_unload=self.config.maximum_unload,
                    maximum_stroke=self.config.maximum_stroke,
                    finish_after_turns=self.config.finish_after_turns,
                    finish_stroke=self.config.finish_stroke,
                    finish_unload=self.config.finish_unload,
                ),
            )
            if decision.adapted:
                stroke, unload = decision.stroke, decision.unload
                window.clear()
                adaptations.append(
                    {
                        "cycle": cycle,
                        "stroke": stroke,
                        "unload": unload,
                        "turns": recorder.roll / (2 * np.pi),
                        "reason": decision.reason,
                    }
                )
            elif decision.reason.startswith("stall"):
                window.clear()
            cycles = cycle + 1
            if self._halt:
                break
            if not self.retained():
                lost = True
                break
        before_hold = recorder.roll
        self._hold_observed(observe, self.config.hold_s)
        audit = audit_roll(recorder.samples)
        return RollGaitResult(
            audit=audit,
            cycles=cycles,
            lost=lost or not self.retained(),
            adaptations=adaptations,
            hold_drift_deg=float(np.degrees(recorder.roll - before_hold)),
        )

    def _cycle_observed(self, observer, stroke: float, unload: float) -> None:
        plant = self.plant
        drive = self.target.copy()
        drive[plant.actuator_of_joint["LFJ2"]] = float(
            np.clip(self.target[plant.actuator_of_joint["LFJ2"]] - stroke, 0.0, 1.6)
        )
        self._hold_observer(drive, self.config.drive_s, observer)
        opened = drive.copy()
        opened[plant.actuator_of_joint["LFJ1"]] = max(
            0.0, self.target[plant.actuator_of_joint["LFJ1"]] - unload
        )
        self._hold_observer(opened, self.config.unload_s, observer)
        back = self.target.copy()
        back[plant.actuator_of_joint["LFJ1"]] = max(
            0.0, self.target[plant.actuator_of_joint["LFJ1"]] - unload
        )
        self._hold_observer(back, self.config.back_s, observer)
        self._hold_observer(self.target, self.config.seat_s, observer)

    def _hold_observed(self, observer, seconds: float) -> None:
        self._hold_observer(self.target, seconds, observer, interrupt=False)

    def _hold_observer(self, command: np.ndarray, seconds: float, observer, interrupt: bool = True) -> None:
        for _ in range(max(1, int(seconds / self.plant.timestep))):
            if interrupt and getattr(self, "_halt", False):
                return
            self.plant.apply(command)
            self.plant.step(observer=observer)
