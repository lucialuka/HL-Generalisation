"""The native ADROIT hand as a control plant.

This module exposes the quantities a model-based controller needs and nothing
else: the palm frame, per-digit kinematic chains with analytic Jacobians, the
solved contact set with its normal forces, the intrinsic tactile array, and the
pose of the manipulated pen.

Every quantity is taken from the unmodified Farama ``AdroitHandPen-v2`` scene.
No geometry, mass, actuator gain or friction coefficient is overridden, so a
result measured here transfers to any other user of the same benchmark assets.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import gymnasium as gym
import gymnasium_robotics
import mujoco
import numpy as np

#: Digit code -> ordered proximal-to-distal joint names.
DIGIT_JOINTS: dict[str, tuple[str, ...]] = {
    "ff": ("FFJ3", "FFJ2", "FFJ1", "FFJ0"),
    "mf": ("MFJ3", "MFJ2", "MFJ1", "MFJ0"),
    "rf": ("RFJ3", "RFJ2", "RFJ1", "RFJ0"),
    "lf": ("LFJ4", "LFJ3", "LFJ2", "LFJ1", "LFJ0"),
    "th": ("THJ4", "THJ3", "THJ2", "THJ1", "THJ0"),
}
WRIST_JOINTS: tuple[str, ...] = ("WRJ1", "WRJ0")
#: Digit code -> site that sits on the centre of the fingertip pad.
DIGIT_TIP_SITE: dict[str, str] = {code: f"Tch_{code}tip" for code in DIGIT_JOINTS}
DIGITS: tuple[str, ...] = tuple(DIGIT_JOINTS)


@dataclass(frozen=True)
class PalmFrame:
    """An orthonormal frame rigidly attached to the palm.

    ``origin`` is the ``S_grasp`` site. ``normal`` is the palm outward normal,
    which is the rotation axis the spin task is defined about. ``tangent_1``
    and ``tangent_2`` span the palm tangent plane and complete a right-handed
    triad, so ``tangent_1 x tangent_2 = normal``.
    """

    origin: np.ndarray
    tangent_1: np.ndarray
    tangent_2: np.ndarray
    normal: np.ndarray

    @property
    def rotation(self) -> np.ndarray:
        """Columns are the frame axes expressed in world coordinates."""
        return np.column_stack((self.tangent_1, self.tangent_2, self.normal))

    def to_local(self, world_point: np.ndarray) -> np.ndarray:
        return self.rotation.T @ (np.asarray(world_point) - self.origin)

    def direction_to_local(self, world_vector: np.ndarray) -> np.ndarray:
        return self.rotation.T @ np.asarray(world_vector)

    def to_world(self, local_point: np.ndarray) -> np.ndarray:
        return self.rotation @ np.asarray(local_point) + self.origin

    def direction_to_world(self, local_vector: np.ndarray) -> np.ndarray:
        return self.rotation @ np.asarray(local_vector)


@dataclass(frozen=True)
class PenState:
    """Pose and twist of the pen, expressed in the palm frame."""

    centre: np.ndarray
    axis: np.ndarray
    linear_velocity: np.ndarray
    angular_velocity: np.ndarray

    @property
    def phase(self) -> float:
        """Heading of the pen axis inside the palm tangent plane, in radians."""
        return float(np.arctan2(self.axis[1], self.axis[0]))

    @property
    def planarity(self) -> float:
        """Length of the pen axis projected on the palm tangent plane.

        Equal to ``cos`` of the tilt out of the plane, so ``1`` means the pen
        lies exactly in the plane it is supposed to spin in and ``0`` means it
        points straight along the spin axis.
        """
        return float(np.hypot(self.axis[0], self.axis[1]))

    @property
    def tilt_deg(self) -> float:
        return float(np.degrees(np.arcsin(np.clip(abs(self.axis[2]), 0.0, 1.0))))


@dataclass(frozen=True)
class ContactPoint:
    """One solved contact between the pen and a named hand body."""

    digit: str
    body: str
    position: np.ndarray
    normal: np.ndarray
    normal_force: float
    tangential_force: float


class HandPlant:
    """Thin, deterministic wrapper around the canonical ADROIT pen scene."""

    #: Bodies that are part of the hand, keyed by the digit that owns them.
    def __init__(self, *, seed: int = 0, environment: str = "AdroitHandPen-v2") -> None:
        gym.register_envs(gymnasium_robotics)
        self._env = gym.make(environment)
        self._task = self._env.unwrapped
        self.model: mujoco.MjModel = self._task.model
        self.data: mujoco.MjData = self._task.data
        self.environment = environment
        self._seed = seed

        self.pen_body = self.model.body("Object").id
        self.pen_geoms = {
            index
            for index in range(self.model.ngeom)
            if self.model.geom_bodyid[index] == self.pen_body
        }
        self.palm_site = self.model.site("S_grasp").id
        self.pen_top_site = self.model.site("object_top").id
        self.pen_bottom_site = self.model.site("object_bottom").id

        self.joint_index = {
            name: self.model.joint(name).id
            for name in (*WRIST_JOINTS, *(j for group in DIGIT_JOINTS.values() for j in group))
        }
        self.actuator_of_joint = {name: self.model.actuator(f"A_{name}").id for name in self.joint_index}
        self.digit_dofs = {
            code: np.array([self.model.joint(name).dofadr[0] for name in joints])
            for code, joints in DIGIT_JOINTS.items()
        }
        self.digit_qpos = {
            code: np.array([self.model.joint(name).qposadr[0] for name in joints])
            for code, joints in DIGIT_JOINTS.items()
        }
        self.digit_actuators = {
            code: np.array([self.actuator_of_joint[name] for name in joints])
            for code, joints in DIGIT_JOINTS.items()
        }
        self.wrist_actuators = np.array([self.actuator_of_joint[name] for name in WRIST_JOINTS])
        self.tip_sites = {code: self.model.site(name).id for code, name in DIGIT_TIP_SITE.items()}
        self._body_digit = self._index_hand_bodies()
        self._jacp = np.zeros((3, self.model.nv))
        self._jacr = np.zeros((3, self.model.nv))
        self._wrench = np.zeros(6)
        self.reset(seed)

    # ------------------------------------------------------------------ setup

    def _index_hand_bodies(self) -> dict[int, str]:
        """Map every body below the palm to the digit that carries it."""
        palm_body = self.model.site_bodyid[self.palm_site]
        owners: dict[int, str] = {}
        for index in range(1, self.model.nbody):
            walker = index
            while walker not in (0, palm_body):
                walker = self.model.body_parentid[walker]
            if walker != palm_body:
                continue
            name = self.model.body(index).name
            owners[index] = next((code for code in DIGIT_JOINTS if name.startswith(code)), "palm")
        owners[palm_body] = "palm"
        return owners

    def reset(self, seed: int | None = None) -> None:
        self._env.reset(seed=self._seed if seed is None else seed)
        mujoco.mj_forward(self.model, self.data)

    def close(self) -> None:
        self._env.close()

    def __enter__(self) -> HandPlant:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ----------------------------------------------------------------- limits

    @cached_property
    def control_range(self) -> np.ndarray:
        """``(nu, 2)`` array of native actuator target limits, in radians."""
        return self.model.actuator_ctrlrange.copy()

    @cached_property
    def position_gain(self) -> np.ndarray:
        """Proportional gain of each position servo, in N*m/rad.

        The ADROIT actuators are ``affine`` bias servos, so the joint torque is
        ``tau_i = gainprm_i * u_i + biasprm1_i * q_i``. With the benchmark
        values ``gainprm_i = -biasprm1_i = k_i`` this is exactly
        ``tau_i = k_i (u_i - q_i)``, a pure proportional position servo with no
        velocity term. Joint damping supplies the only rate feedback.
        """
        return self.model.actuator_gainprm[:, 0].copy()

    @cached_property
    def rest_control(self) -> np.ndarray:
        """Native actuator targets that hold the documented reset posture."""
        return np.clip(
            np.zeros(self.model.nu),
            self.control_range[:, 0],
            self.control_range[:, 1],
        )

    # ------------------------------------------------------------------ state

    @property
    def time(self) -> float:
        return float(self.data.time)

    @property
    def timestep(self) -> float:
        return float(self.model.opt.timestep)

    def palm_frame(self) -> PalmFrame:
        rotation = self.data.site_xmat[self.palm_site].reshape(3, 3)
        # Site axes: x runs along the fingers, y is the palm outward normal,
        # z runs across the knuckles. Reorder so the normal is the third axis
        # and the triad stays right-handed.
        across, along, normal = rotation[:, 2], rotation[:, 0], rotation[:, 1]
        return PalmFrame(
            origin=self.data.site_xpos[self.palm_site].copy(),
            tangent_1=across.copy(),
            tangent_2=np.cross(normal, across),
            normal=normal.copy(),
        )

    def pen_state(self, frame: PalmFrame | None = None) -> PenState:
        frame = self.palm_frame() if frame is None else frame
        top = self.data.site_xpos[self.pen_top_site]
        bottom = self.data.site_xpos[self.pen_bottom_site]
        direction = top - bottom
        axis = direction / np.linalg.norm(direction)
        centre = 0.5 * (top + bottom)
        mujoco.mj_objectVelocity(
            self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, self.pen_body, self._wrench, 0
        )
        return PenState(
            centre=frame.to_local(centre),
            axis=frame.direction_to_local(axis),
            linear_velocity=frame.direction_to_local(self._wrench[3:6]),
            angular_velocity=frame.direction_to_local(self._wrench[0:3]),
        )

    def pen_length(self) -> float:
        return float(
            np.linalg.norm(
                self.data.site_xpos[self.pen_top_site] - self.data.site_xpos[self.pen_bottom_site]
            )
        )

    def wrist_speed(self) -> float:
        """Largest absolute wrist joint rate, in rad/s."""
        dofs = [self.model.joint(name).dofadr[0] for name in WRIST_JOINTS]
        return float(np.max(np.abs(self.data.qvel[dofs])))

    # --------------------------------------------------------------- contacts

    def pen_contacts(self, minimum_force: float = 0.0) -> list[ContactPoint]:
        """Solved pen contacts whose normal force clears ``minimum_force``."""
        frame = self.palm_frame()
        points: list[ContactPoint] = []
        for index in range(self.data.ncon):
            contact = self.data.contact[index]
            first, second = int(contact.geom[0]), int(contact.geom[1])
            if (first in self.pen_geoms) == (second in self.pen_geoms):
                continue
            other = second if first in self.pen_geoms else first
            mujoco.mj_contactForce(self.model, self.data, index, self._wrench)
            normal_force = float(self._wrench[0])
            if normal_force < minimum_force:
                continue
            body = int(self.model.geom_bodyid[other])
            points.append(
                ContactPoint(
                    digit=self._body_digit.get(body, "external"),
                    body=self.model.body(body).name,
                    position=frame.to_local(contact.pos),
                    normal=frame.direction_to_local(contact.frame[:3]),
                    normal_force=normal_force,
                    tangential_force=float(np.linalg.norm(self._wrench[1:3])),
                )
            )
        return points

    def tactile(self) -> dict[str, float]:
        """Intrinsic ADROIT touch sensors, in newtons, keyed by site name."""
        readings: dict[str, float] = {}
        for index in range(self.model.nsensor):
            if self.model.sensor_type[index] != mujoco.mjtSensor.mjSENS_TOUCH:
                continue
            address = self.model.sensor_adr[index]
            readings[self.model.sensor(index).name] = float(self.data.sensordata[address])
        return readings

    # ------------------------------------------------------------- kinematics

    def tip_position(self, digit: str, frame: PalmFrame | None = None) -> np.ndarray:
        frame = self.palm_frame() if frame is None else frame
        return frame.to_local(self.data.site_xpos[self.tip_sites[digit]])

    def tip_jacobian(self, digit: str, frame: PalmFrame | None = None) -> np.ndarray:
        """Translational Jacobian of the fingertip in palm coordinates.

        Returns a ``(3, n_digit)`` matrix ``J`` with ``v = J qdot`` where
        ``qdot`` are the rates of that digit's joints only and ``v`` is the
        fingertip velocity expressed in the palm frame. Restricting the columns
        to one digit is exact here because the palm is the common fixed base of
        all five chains, so no digit's joints move another digit's tip.
        """
        frame = self.palm_frame() if frame is None else frame
        mujoco.mj_jacSite(self.model, self.data, self._jacp, self._jacr, self.tip_sites[digit])
        return frame.rotation.T @ self._jacp[:, self.digit_dofs[digit]]

    def digit_angles(self, digit: str) -> np.ndarray:
        return self.data.qpos[self.digit_qpos[digit]].copy()

    def digit_limits(self, digit: str) -> np.ndarray:
        """``(n_digit, 2)`` native target limits for one digit's actuators."""
        return self.control_range[self.digit_actuators[digit]]

    # ----------------------------------------------------------------- stepping

    def apply(self, control: np.ndarray) -> None:
        np.clip(control, self.control_range[:, 0], self.control_range[:, 1], out=self.data.ctrl)

    def step(self, substeps: int = 1, observer=None) -> None:
        for _ in range(substeps):
            mujoco.mj_step(self.model, self.data)
            if observer is not None:
                observer(self)

    @property
    def warnings(self) -> int:
        return int(self.data.warning.number.sum())
