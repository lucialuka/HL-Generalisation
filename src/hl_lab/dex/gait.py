"""Closed-loop finger gait for in-hand pen rotation.

The gait is a state machine, not an open-loop tape. Each cycle chooses a
driving finger from the contacts that currently exist, drives that finger
while the others unload, returns the driver, and regrasps if the pen has
drifted. The wrist is held at the grasp target for the whole trial, so any
measured rotation is produced by the fingers.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .measure import SpinProtocol, SpinRecorder, audit
from .plant import HandPlant

#: Side-supported grasp. The palm is rolled so the pen rests on finger pads
#: rather than being pressed into the palm, which is the configuration in
#: which yaw is otherwise locked by torsional friction.
SIDE_GRASP = {
    "WRJ0": -0.79,
    "WRJ1": -0.50,
    "THJ4": 0.2,
    "THJ3": 0.9,
    "THJ0": -1.2,
    **{
        f"{digit}{joint}": value
        for digit in ("FF", "MF", "RF", "LF")
        for joint, value in (("J2", 0.8), ("J1", 1.1), ("J0", 1.0))
    },
}

FINGERS = ("FF", "MF", "RF", "LF")
DIGIT_OF = {"FF": "ff", "MF": "mf", "RF": "rf", "LF": "lf"}


@dataclass
class GaitConfig:
    drive_s: float = 0.45
    return_s: float = 0.12
    unload: float = 0.25
    stroke: float = 0.40
    recenter_s: float = 0.35
    drift_limit_m: float = 0.055
    max_cycles: int = 40
    seed: int = 0


@dataclass
class GaitResult:
    audit: dict
    cycles: int
    lost: bool
    history: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "audit": self.audit,
            "cycles": self.cycles,
            "lost": self.lost,
            "history": self.history,
        }


class FingerGait:
    def __init__(self, plant: HandPlant, config: GaitConfig | None = None) -> None:
        self.plant = plant
        self.config = config or GaitConfig()
        self.target = plant.rest_control.copy()

    def grasp(self, seconds: float = 1.8) -> None:
        for name, value in SIDE_GRASP.items():
            self.target[self.plant.actuator_of_joint[name]] = value
        start = self.plant.rest_control.copy()
        steps = int(seconds / self.plant.timestep)
        ramp = max(1, int(0.5 / self.plant.timestep))
        for index in range(steps):
            blend = min(1.0, index / ramp)
            self.plant.apply(start + blend * (self.target - start))
            self.plant.step()

    def _clip(self, command: np.ndarray) -> np.ndarray:
        limits = self.plant.control_range
        return np.clip(command, limits[:, 0], limits[:, 1])

    def _command(self, offsets: dict[str, float]) -> np.ndarray:
        command = self.target.copy()
        for name, delta in offsets.items():
            command[self.plant.actuator_of_joint[name]] += delta
        return self._clip(command)

    def choose_driver(self) -> str:
        """Prefer a finger that is currently touching the pen."""
        touching = {contact.digit for contact in self.plant.pen_contacts(0.02)}
        for finger in ("LF", "MF", "FF", "RF"):
            if DIGIT_OF[finger] in touching:
                return finger
        return "LF"

    def _play(self, offsets_at, duration: float, observer) -> None:
        steps = max(1, int(duration / self.plant.timestep))
        for index in range(steps):
            phase = (index + 1) / steps
            self.plant.apply(self._command(offsets_at(phase)))
            self.plant.step(observer=observer)

    def stroke(self, driver: str, observer) -> None:
        config = self.config
        others = [finger for finger in FINGERS if finger != driver]

        def drive(phase: float) -> dict[str, float]:
            offsets = {f"{driver}J3": -config.stroke * phase}
            for finger in others:
                offsets[f"{finger}J1"] = -config.unload * phase
                offsets[f"{finger}J2"] = -0.5 * config.unload * phase
            return offsets

        def retract(phase: float) -> dict[str, float]:
            offsets = {f"{driver}J3": -config.stroke * (1.0 - phase)}
            # Hold the driver slightly open for the whole return. A brief lift
            # was not enough to stop the pad dragging the pen back.
            offsets[f"{driver}J2"] = -0.20
            light = max(0.0, 1.0 - 2.0 * phase)
            for finger in others:
                offsets[f"{finger}J1"] = -config.unload * light
                offsets[f"{finger}J2"] = -0.5 * config.unload * light
            return offsets

        self._play(drive, config.drive_s, observer)
        self._play(retract, config.return_s, observer)

    def recenter(self, observer) -> None:
        """Return every finger to the grasp target and let the pen settle.

        Squeezing past the grasp was measured to push the pen farther out, so
        recovery is a return to the known support pose rather than a stronger
        close.
        """
        steps = max(1, int(self.config.recenter_s / self.plant.timestep))
        start = self.plant.data.ctrl.copy()
        for index in range(steps):
            blend = (index + 1) / steps
            self.plant.apply(start + blend * (self.target - start))
            self.plant.step(observer=observer)

    def retained(self) -> bool:
        pen = self.plant.pen_state()
        return bool(np.linalg.norm(pen.centre) <= 0.095 and pen.planarity >= 0.58)

    def run(self) -> GaitResult:
        recorder = SpinRecorder(self.plant)
        self.grasp()
        history = []
        lost = False
        cycles = 0
        for cycle in range(self.config.max_cycles):
            if not self.retained():
                lost = True
                break
            driver = self.choose_driver()
            before = self.plant.pen_state().phase
            self.stroke(driver, recorder)
            pen = self.plant.pen_state()
            if np.linalg.norm(pen.centre) > self.config.drift_limit_m or pen.tilt_deg > 32.0:
                self.recenter(recorder)
            history.append(
                {
                    "cycle": cycle,
                    "driver": driver,
                    "phase_before": before,
                    "phase_after": self.plant.pen_state().phase,
                    "palm_distance_m": float(np.linalg.norm(self.plant.pen_state().centre)),
                    "tilt_deg": self.plant.pen_state().tilt_deg,
                }
            )
            cycles += 1
            if not self.retained():
                lost = True
                break
        result = audit(recorder.samples, self.plant.timestep, SpinProtocol())
        return GaitResult(audit=result.to_dict(), cycles=cycles, lost=lost, history=history)
