"""Controlled pen and fingertip probes in the unchanged ADROIT Pen model."""

from copy import copy
from itertools import product

import mujoco
import numpy as np

from .model import FINGERS


class PenProbe:
    def __init__(self, env):
        self.model = env.model
        self.rest = mujoco.MjData(self.model)
        mujoco.mj_copyData(self.rest, self.model, env.data)
        self.rest.qvel[:] = 0
        joints = self.model.actuator_trnid[:, 0]
        address = self.model.jnt_qposadr[joints]
        self.rest.ctrl[:] = np.clip(self.rest.qpos[address], *self.model.actuator_ctrlrange.T)
        mujoco.mj_forward(self.model, self.rest)
        self.pen = self.model.geom("pen").id
        self.body = self.model.body("Object").id
        slides = [self.model.joint(name).id for name in ("OBJTx", "OBJTy", "OBJTz")]
        self.translation = self.model.jnt_qposadr[slides]
        self.velocity = self.model.jnt_dofadr[slides]
        self.axes = self.rest.xaxis[slides].T.copy()
        self.origin = self.rest.xpos[self.body].copy() - self.axes @ self.rest.qpos[self.translation]

    def place(self, data: mujoco.MjData, position: np.ndarray) -> None:
        data.qpos[self.translation] = self.axes.T @ (position - self.origin)
        mujoco.mj_kinematics(self.model, data)

    def gravity(self) -> dict:
        position = np.array([0.31, 0.23, 0.61])
        mass = self.model.body_mass[self.body]
        armature = self.model.dof_armature[self.velocity]
        friction = self.model.dof_frictionloss[self.velocity]
        samples = []
        for divisor, ideal in product((1, 2, 4), (False, True)):
            model = copy(self.model)
            model.opt.timestep /= divisor
            if ideal:
                # The analytical reference removes virtual losses from the six pen joints on a scratch copy.
                free_joints = model.jnt_dofadr[model.jnt_bodyid == self.body]
                model.dof_armature[free_joints] = 0
                model.dof_frictionloss[free_joints] = 0
            projected_gravity = self.axes.T @ model.opt.gravity
            thrust = mass * projected_gravity
            local_acceleration = (
                thrust / mass
                if ideal
                else np.sign(thrust) * np.maximum(abs(thrust) - friction, 0) / (mass + armature)
            )
            acceleration = self.axes @ local_acceleration
            data = mujoco.MjData(model)
            mujoco.mj_copyData(data, model, self.rest)
            self.place(data, position)
            steps = round(0.1 / model.opt.timestep)
            max_pen_contacts = 0
            for _ in range(steps):
                mujoco.mj_step(model, data)
                max_pen_contacts = max(max_pen_contacts, int(np.count_nonzero(data.contact.geom == self.pen)))
            mujoco.mj_kinematics(model, data)
            elapsed = steps * model.opt.timestep
            expected_discrete = position + 0.5 * acceleration * elapsed * (elapsed + model.opt.timestep)
            expected_continuous = position + 0.5 * acceleration * elapsed**2
            samples.append(
                {
                    "model": "idealized reference" if ideal else "upstream",
                    "dt_s": model.opt.timestep,
                    "held_out_of_contact": max_pen_contacts == 0,
                    "position_error_to_semi_implicit_euler_m": float(
                        np.linalg.norm(data.xpos[self.body] - expected_discrete)
                    ),
                    "position_error_to_continuous_m": float(
                        np.linalg.norm(data.xpos[self.body] - expected_continuous)
                    ),
                    "velocity_error_m_s": float(
                        np.linalg.norm(self.axes @ data.qvel[self.velocity] - acceleration * elapsed)
                    ),
                    "predicted_world_acceleration_m_s2": acceleration.tolist(),
                    "warnings": int(data.warning.number.sum()),
                }
            )
        passed = all(
            row["held_out_of_contact"]
            and row["position_error_to_semi_implicit_euler_m"] < 1e-10
            and row["velocity_error_m_s"] < 1e-10
            and row["warnings"] == 0
            for row in samples
        )
        return {
            "passed": passed,
            "horizon_s": 0.1,
            "pen_mass_kg": float(mass),
            "slide_armature_kg": armature.tolist(),
            "slide_breakaway_friction_n": friction.tolist(),
            "runs": samples,
        }

    def distance(self, data: mujoco.MjData, fingertip: int) -> float:
        return mujoco.mj_geomDistance(self.model, data, fingertip, self.pen, 0.5, None)

    def find_contact(self, code: str) -> tuple[dict, np.ndarray | None, np.ndarray | None]:
        model = self.model
        fingertip = model.geom(f"C_{code}distal").id
        sensor = model.sensor(f"ST_Tch_{code}tip").adr[0]
        tip_position = self.rest.geom_xpos[fingertip].copy()
        data = mujoco.MjData(model)
        mujoco.mj_copyData(data, model, self.rest)
        wrench = np.zeros(6)
        best = None
        for vector in product((-1.0, 0.0, 1.0), repeat=3):
            direction = np.array(vector)
            norm = np.linalg.norm(direction)
            if norm == 0:
                continue
            direction /= norm
            lo, hi = 0.0, 0.18
            for _ in range(21):
                mid = (lo + hi) / 2
                self.place(data, tip_position + mid * direction)
                if self.distance(data, fingertip) < -0.00035:
                    lo = mid
                else:
                    hi = mid
            position = tip_position + lo * direction
            self.place(data, position)
            mujoco.mj_forward(model, data)
            contacts = data.contact.geom
            matches = np.flatnonzero(
                np.any(contacts == fingertip, axis=1) & np.any(contacts == self.pen, axis=1)
            )
            if len(matches) == 0:
                continue
            match = int(matches[0])
            mujoco.mj_contactForce(model, data, match, wrench)
            if wrench[0] < 0.01:
                continue
            contact = data.contact[match]
            load, touch = float(wrench[0]), float(data.sensordata[sensor])
            unrelated = int(np.count_nonzero(np.any(contacts == self.pen, axis=1)) - len(matches))
            friction_axes = contact.friction[: contact.dim - 1]
            ratio = float(np.linalg.norm(wrench[1 : contact.dim] / friction_axes) / load)
            clearance = contact.dist
            self.place(data, position + 0.004 * direction)
            free = self.distance(data, fingertip)
            row = {
                "penetration_m": float(-clearance),
                "separated_gap_m": free,
                "normal_force_n": load,
                "touch_sensor_n": touch,
                "friction_utilization": ratio,
                "other_pen_contacts": unrelated,
            }
            ranking = (touch > 0, free > 0, -unrelated, -abs(load - 0.5))
            if best is None or ranking > best[0]:
                best = ranking, row, position.copy(), direction.copy()
        if best is None:
            return (
                {"passed": False, "finger": FINGERS[code], "reason": "No loaded pen contact located"},
                None,
                None,
            )
        _, row, position, direction = best
        row["finger"] = FINGERS[code]
        row["passed"] = (
            0 < row["penetration_m"] < 0.001
            and row["separated_gap_m"] > 0
            and row["touch_sensor_n"] > 0
            and row["friction_utilization"] <= 1.001
        )
        return row, position, direction

    def impact(self, code: str, position: np.ndarray, direction: np.ndarray) -> dict:
        entries = []
        fingertip = self.model.geom(f"C_{code}distal").id
        wrench = np.zeros(6)
        for divisor in (1, 2, 4):
            model = copy(self.model)
            model.opt.timestep /= divisor
            data = mujoco.MjData(model)
            mujoco.mj_copyData(data, model, self.rest)
            self.place(data, position + 0.002 * direction)
            data.qvel[self.velocity] = self.axes.T @ (-0.25 * direction)
            impulse = 0.0
            events = 0
            for _ in range(round(0.024 / model.opt.timestep)):
                mujoco.mj_step(model, data)
                for index, (first, second) in enumerate(data.contact.geom):
                    if {first, second} == {self.pen, fingertip}:
                        mujoco.mj_contactForce(model, data, index, wrench)
                        impulse += float(wrench[0]) * model.opt.timestep
                        events += int(wrench[0] > 0.01)
            mujoco.mj_kinematics(model, data)
            entries.append(
                {
                    "dt_s": model.opt.timestep,
                    "tip_impulse_n_s": impulse,
                    "loaded_substeps": events,
                    "pen_position_m": data.xpos[self.body].copy(),
                    "warnings": int(data.warning.number.sum()),
                }
            )
        terminal = entries[-1]["pen_position_m"]
        for row in entries:
            row["displacement_delta_to_quarter_step_m"] = float(
                np.linalg.norm(row["pen_position_m"] - terminal)
            )
            row["pen_position_m"] = row["pen_position_m"].tolist()
        return {
            "passed": all(
                row["loaded_substeps"] > 0
                and row["warnings"] == 0
                and row["displacement_delta_to_quarter_step_m"] < 0.004
                for row in entries
            ),
            "runs": entries,
        }

    def fingertips(self) -> dict:
        reports = []
        for code in FINGERS:
            row, position, direction = self.find_contact(code)
            if position is not None and direction is not None:
                row["impact"] = self.impact(code, position, direction)
                row["passed"] &= row["impact"]["passed"]
            reports.append(row)
        return {"passed": all(row["passed"] for row in reports), "digits": reports}
