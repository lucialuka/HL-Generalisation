"""Short-horizon shooting controller for in-hand pen rotation.

At each decision the controller copies the simulator state, rolls a small set
of finger commands forward, and keeps the command whose predicted pen yaw
advances without losing the pen. The rollout uses the same plant the trial
runs on, so this is a privileged controller: it is an upper bound on what a
model-based method can do with perfect state, not a deployable policy.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from .gait import SIDE_GRASP
from .measure import SpinProtocol, SpinRecorder, audit
from .plant import HandPlant

FINGERS = ("FF", "MF", "RF", "LF")


@dataclass
class MPCConfig:
    horizon_s: float = 0.12
    control_s: float = 0.04
    yaw_weight: float = 1.0
    spin_sign: float = 1.0
    drift_weight: float = 18.0
    tilt_weight: float = 0.4
    seed: int = 0
    duration_s: float = 8.0


def _snapshot(plant: HandPlant) -> tuple:
    data = plant.data
    return (
        data.qpos.copy(),
        data.qvel.copy(),
        data.ctrl.copy(),
        data.qacc_warmstart.copy(),
        float(data.time),
    )


def _restore(plant: HandPlant, snap: tuple) -> None:
    data = plant.data
    data.qpos[:] = snap[0]
    data.qvel[:] = snap[1]
    data.ctrl[:] = snap[2]
    data.qacc_warmstart[:] = snap[3]
    mujoco.mj_forward(plant.model, data)
    data.time = snap[4]


def _candidates(base: np.ndarray, plant: HandPlant) -> list[np.ndarray]:
    """A small, structured action set around the current grasp."""
    actions = [base.copy()]
    limits = plant.control_range
    for finger in FINGERS:
        for joint, delta in (
            ("J3", 0.40),
            ("J3", -0.40),
            ("J3", 0.25),
            ("J3", -0.25),
            ("J2", 0.35),
            ("J2", -0.30),
            ("J1", 0.25),
            ("J1", -0.30),
            ("J0", -0.25),
        ):
            command = base.copy()
            index = plant.actuator_of_joint[finger + joint]
            command[index] = np.clip(base[index] + delta, limits[index, 0], limits[index, 1])
            actions.append(command)
        # Break a settled contact: open one finger while the others stay put.
        command = base.copy()
        for joint in ("J1", "J2"):
            index = plant.actuator_of_joint[finger + joint]
            command[index] = np.clip(base[index] - 0.35, limits[index, 0], limits[index, 1])
        actions.append(command)
    # Opposing pair: one finger flexes while its neighbour extends.
    for first, second in (("FF", "MF"), ("MF", "RF"), ("RF", "LF"), ("LF", "TH")):
        command = base.copy()
        if first != "TH":
            index = plant.actuator_of_joint[first + "J3"]
            command[index] = np.clip(base[index] + 0.22, limits[index, 0], limits[index, 1])
        if second != "TH":
            index = plant.actuator_of_joint[second + "J3"]
            command[index] = np.clip(base[index] - 0.22, limits[index, 0], limits[index, 1])
        actions.append(command)
    return actions


def _score(plant: HandPlant, yaw_before: float, config: MPCConfig) -> float:
    pen = plant.pen_state()
    yaw_after = pen.phase
    delta = (yaw_after - yaw_before + np.pi) % (2 * np.pi) - np.pi
    drift = float(np.linalg.norm(pen.centre))
    lost = drift > 0.09 or pen.planarity < 0.58
    contacts = plant.pen_contacts(0.02)
    palm = any(contact.digit == "palm" or "metacarpal" in contact.body for contact in contacts)
    # spin_sign selects the commanded direction. A score that kept only the
    # positive increment would make a clockwise spin invisible.
    direction = 1.0 if config.spin_sign >= 0 else -1.0
    score = config.yaw_weight * direction * delta - config.drift_weight * max(0.0, drift - 0.04)
    score -= config.tilt_weight * np.radians(pen.tilt_deg)
    if not contacts:
        score -= 0.5
    # A palm contact aligns the contact normal with the spin axis. Torsional
    # friction then locks yaw, which is the stall this controller must avoid.
    if palm:
        score -= 1.5
    if lost:
        score -= 5.0
    return float(score)


class ShootingMPC:
    def __init__(self, plant: HandPlant, config: MPCConfig | None = None) -> None:
        self.plant = plant
        self.config = config or MPCConfig()

    def grasp(self) -> np.ndarray:
        target = self.plant.rest_control.copy()
        for name, value in SIDE_GRASP.items():
            target[self.plant.actuator_of_joint[name]] = value
        start = self.plant.rest_control.copy()
        steps = int(1.8 / self.plant.timestep)
        ramp = max(1, int(0.5 / self.plant.timestep))
        for index in range(steps):
            blend = min(1.0, index / ramp)
            self.plant.apply(start + blend * (target - start))
            self.plant.step()
        return target

    def run(self) -> dict:
        config = self.config
        recorder = SpinRecorder(self.plant)
        grasp = self.grasp()
        command = grasp.copy()
        steps = int(config.duration_s / config.control_s)
        horizon = max(1, int(config.horizon_s / self.plant.timestep))
        hold = max(1, int(config.control_s / self.plant.timestep))
        for _ in range(steps):
            snap = _snapshot(self.plant)
            yaw = self.plant.pen_state().phase
            best_score = -1e9
            best = command
            # Candidates are offsets from the grasp, not from the previous
            # command. Offsetting the previous command lets the hand walk
            # into its joint limits and never return to a support pose.
            for candidate in _candidates(grasp, self.plant):
                _restore(self.plant, snap)
                self.plant.apply(candidate)
                for _ in range(horizon):
                    self.plant.step()
                score = _score(self.plant, yaw, config)
                if score > best_score:
                    best_score = score
                    best = candidate
            _restore(self.plant, snap)
            command = best
            self.plant.apply(command)
            for _ in range(hold):
                self.plant.step(observer=recorder)
            pen = self.plant.pen_state()
            if np.linalg.norm(pen.centre) > 0.10 or pen.planarity < 0.55:
                break
        result = audit(recorder.samples, self.plant.timestep, SpinProtocol())
        return result.to_dict()
