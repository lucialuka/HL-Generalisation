"""A free-floating quadruped with joint-only control during an aerial recovery."""

from dataclasses import dataclass
from math import acos, atan2, cos, hypot, pi, sin, sqrt

import mujoco
import numpy as np

from .scenes import appearance

UPPER = 0.175
LOWER = 0.176
HIP_X = 0.162
HIP_Y = 0.116
HIP_SPACER = 0.050
LEGS = (("FL", HIP_X, HIP_Y), ("FR", HIP_X, -HIP_Y), ("RL", -HIP_X, HIP_Y), ("RR", -HIP_X, -HIP_Y))
ACTUATORS = ("abd", "hip", "knee")
STANDING = np.tile([0.0, 0.74, -1.48], (4, 1))


@dataclass(frozen=True)
class Release:
    angular_speed: float = 8.4
    vertical_speed: float = 2.95
    horizontal_speed: float = 0.0
    lateral_speed: float = 0.0
    friction: float = 0.75
    roll: float = 0.0
    yaw_rate: float = 0.0
    rise: float = 0.48


def leg_xml(name: str, x: float, y: float) -> str:
    side = 1 if y > 0 else -1
    return f"""
    <body name="{name}-abductor" pos="{x} {y} .003">
      <joint name="{name}-abd" axis="1 0 0" range="-.70 .70"/>
      <geom type="sphere" size=".034" mass=".19" material="frame"/>
      <body name="{name}-thigh" pos="0 {side * HIP_SPACER} 0">
        <joint name="{name}-hip" axis="0 1 0" range="-1.1 2.10"/>
        <geom type="capsule" fromto="0 0 -.015 0 0 {-UPPER + 0.018}" size=".028" mass=".45"
              material="accent"/>
        <body name="{name}-shin" pos="0 0 {-UPPER}">
          <joint name="{name}-knee" axis="0 1 0" range="-2.68 -.22"/>
          <geom type="capsule" fromto="0 0 -.018 0 0 {-LOWER + 0.033}" size=".016" mass=".25"
                material="frame"/>
          <geom name="{name}-foot" type="sphere" pos="0 0 {-LOWER}" size=".026" mass=".07"
                rgba=".87 .54 .22 1"/>
        </body>
      </body>
    </body>"""


def acrobat_mjcf(release: Release, dt: float) -> str:
    legs = "\n".join(leg_xml(*leg) for leg in LEGS)
    motors = "\n".join(
        f'<motor name="{name}-{joint}" joint="{name}-{joint}" ctrlrange="-28 28"/>'
        for name, _, _ in LEGS
        for joint in ACTUATORS
    )
    return f"""<mujoco model="Quadruped aerial recovery">
    <compiler angle="radian"/>
    <option timestep="{dt}" integrator="implicitfast" solver="Newton" iterations="40"
            tolerance="1e-9" cone="elliptic"><flag autoreset="disable"/></option>
    {appearance("1.75 -2.42 1.37", "0.81 .59 0 -.19 .26 .94")}
    <default>
      <joint damping=".22" armature=".014" frictionloss=".08"/>
      <geom friction="{release.friction} .003 .00025" condim="4" solref=".010 1"
            solimp=".90 .98 .002"/>
    </default>
    <worldbody>
      <geom name="floor" type="plane" size="4 4 .04" material="deck"/>
      <geom type="box" pos="0 0 .0003" size=".006 .69 .0003" contype="0" conaffinity="0" material="accent"/>
      <body name="trunk" pos="0 0 {release.rise}">
        <freejoint name="floating"/>
        <geom name="chassis" type="box" size=".190 .116 .049" mass="5.1" material="frame"/>
        <geom name="nose" type="box" pos=".178 0 .006" size=".041 .068 .032" mass=".18"
              rgba=".16 .85 .78 1"/>
        {legs}
      </body>
    </worldbody>
    <actuator>{motors}</actuator>
    </mujoco>"""


def cop_loads(locations: np.ndarray, goal: np.ndarray) -> np.ndarray:
    """Assign nonnegative loads around a desired center of pressure."""
    count = len(locations)
    if count == 1:
        return np.ones(1)
    if count == 2:
        delta = locations[1] - locations[0]
        fraction = float((goal - locations[0]) @ delta) / max(1e-6, float(delta @ delta))
        weight = max(0.0, min(1.0, fraction))
        return np.array([1.0 - weight, weight])
    if count == 3:
        first, second = locations[:2] - locations[2]
        target = goal - locations[2]
        determinant = first[0] * second[1] - first[1] * second[0]
        if abs(determinant) < 1e-6:
            return np.full(3, 1 / 3)
        a = (target[0] * second[1] - target[1] * second[0]) / determinant
        b = (first[0] * target[1] - first[1] * target[0]) / determinant
        weights = np.maximum([a, b, 1.0 - a - b], 0.0)
        return weights / weights.sum()
    xs = (locations[2:, 0].mean(), locations[:2, 0].mean())
    ys = (locations[1::2, 1].mean(), locations[::2, 1].mean())
    front = max(0.0, min(1.0, (goal[0] - xs[0]) / max(1e-3, xs[1] - xs[0])))
    left = max(0.0, min(1.0, (goal[1] - ys[0]) / max(1e-3, ys[1] - ys[0])))
    return np.array([front * left, front * (1 - left), (1 - front) * left, (1 - front) * (1 - left)])


class Acrobat:
    name = "acrobat"
    duration = 1.7
    period = 0.005

    def __init__(
        self,
        release: Release = Release(),
        *,
        mode: str = "fixed",
        dt: float = 0.001,
        extension_lead: float = 0.12,
        contraction: float = 2.35,
        trim: float = 0.0,
        tuck_gain: float = 0.0,
        allocation: str = "least-squares",
        recovery: str = "original",
        settle_after: float = 0.18,
    ):
        self.xml = acrobat_mjcf(release, dt)
        self.model = mujoco.MjModel.from_xml_string(self.xml)
        self.data = mujoco.MjData(self.model)
        self.data.qpos[3:7] = cos(release.roll / 2), sin(release.roll / 2), 0, 0
        self.joints = self.data.qpos[7:].reshape(4, 3)
        self.velocities = self.data.qvel[6:].reshape(4, 3)
        self.joints[:] = STANDING
        self.data.qvel[:6] = (
            release.horizontal_speed,
            release.lateral_speed,
            release.vertical_speed,
            0.0,
            release.angular_speed,
            release.yaw_rate,
        )
        mujoco.mj_forward(self.model, self.data)
        self.trunk = self.model.body("trunk").id
        self.floor = self.model.geom("floor").id
        self.feet = np.array([self.model.geom(f"{name}-foot").id for name, _, _ in LEGS])
        self.mode = mode
        self.extension_lead = extension_lead
        self.contraction = contraction
        self.trim = trim
        self.tuck_gain = tuck_gain
        self.allocation = allocation
        self.recovery = recovery
        self.settle_after = settle_after
        self.release_rate = float(self.data.qvel[4])
        self.phase = "tuck"
        self.angle = 0.0
        self.pitch = 0.0
        self.max_angle = 0.0
        self.peak_rate = 0.0
        self.touchdown = None
        self.touch_angle = None
        self.body_strike = False
        self.substep_strike = False
        self.foot_geoms = set(self.feet)
        self.inverted = False
        self.stable_ticks = 0
        self.max_stable = 0
        self.foot_count = 0
        self.stance = False
        self.supporting: tuple[int, ...] = ()
        self.max_height = float(self.data.qpos[2])
        self.desired = STANDING.copy()
        self.gain_p = np.array([45.0, 53.0, 58.0])
        self.gain_d = np.array([2.4, 2.5, 2.7])
        self.torque = self.data.ctrl.reshape(4, 3)
        self.linear_jacobian = np.empty((3, self.model.nv))
        self.wrench = np.empty(3)
        self.mass = mujoco.mj_getTotalmass(self.model)

    def command(self) -> None:
        pose = self.data.qpos
        v = self.data.qvel
        z = pose[2]
        remaining = (v[2] + sqrt(v[2] ** 2 + 19.62 * max(0.0, z - 0.29))) / 9.81
        if self.touchdown is None:
            lead = self.extension_lead
            if self.mode != "fixed":
                excess = self.angle + max(0.0, v[4]) * remaining - 2 * pi
                lead += max(-0.10, min(0.16, excess * 0.15))
            extend = remaining < lead and v[2] < 0.0
            self.phase = "extend" if extend else "tuck"
            if extend:
                self.desired[:] = STANDING
            else:
                contract = self.contraction
                if self.mode != "fixed":
                    contract = max(1.38, min(2.62, contract + self.tuck_gain * (8.65 - self.release_rate)))
                self.desired[:] = 0.0, 0.51 * contract + self.trim, -contract
            if self.mode == "hybrid" and extend:
                self.place_feet(0.271, 0.11)
        else:
            elapsed = self.data.time - self.touchdown
            self.phase = "absorb" if elapsed < 0.17 else "balance"
            if self.recovery == "settle" and self.mode == "hybrid" and elapsed >= self.settle_after:
                orientation = self.data.xmat[self.trunk]
                self.stance |= orientation[8] > 0.88 and abs(v[2]) < 0.43 and abs(v[4]) < 2.8
            if self.mode == "hybrid":
                height = 0.240 + 0.021 * min(1.0, elapsed / 0.29)
                if self.stance:
                    self.phase = "settle stance"
                    self.desired[:] = STANDING
                else:
                    self.place_feet(height, 0.18)
            else:
                self.desired[:] = STANDING
        self.torque[:] = self.gain_p * (self.desired - self.joints) - self.gain_d * self.velocities
        if self.mode == "hybrid" and self.supporting and not self.stance:
            self.support_torque()
        np.clip(self.torque, -28.0, 28.0, out=self.torque)

    def support_torque(self) -> None:
        position = self.data.qpos[:3]
        velocity = self.data.qvel
        trunk = self.data.xmat[self.trunk]
        roll = atan2(-trunk[5], trunk[8])
        normal = self.mass * max(0.5, min(64.0, 9.81 + 145 * (0.273 - position[2]) - 14 * velocity[2]))
        moment_x = -34 * roll - 4.2 * velocity[3]
        moment_y = -44 * self.pitch - 6.4 * velocity[4]
        indices = list(self.supporting)
        locations = self.data.geom_xpos[self.feet[indices], :2] - position[:2]
        if self.allocation == "projected":
            shares = normal * cop_loads(locations, np.array([-moment_y, moment_x]) / normal)
        else:
            allocation = np.vstack((np.ones(len(indices)), locations.T))
            target = np.array([normal, -moment_y, moment_x])
            shares = np.linalg.lstsq(allocation, target, rcond=0.10)[0]
            np.maximum(shares, 0, out=shares)
            total = float(shares.sum())
            if total > 0:
                shares *= normal / total
            else:
                shares.fill(normal / len(shares))
        friction = np.clip(-0.49 * velocity[:2], -0.53, 0.53)
        yaw_damping = -1.0 * velocity[5] / max(0.035, float((locations * locations).sum()))
        for leg, force, (x, y) in zip(indices, shares, locations, strict=True):
            mujoco.mj_jacGeom(self.model, self.data, self.linear_jacobian, None, int(self.feet[leg]))
            columns = slice(6 + 3 * leg, 9 + 3 * leg)
            fx, fy = force * friction
            if self.recovery != "original" and len(indices) > 1:
                fx -= y * yaw_damping
                fy += x * yaw_damping
                limit = max(1.0, hypot(fx, fy) / max(1e-6, 0.52 * force))
                fx, fy = fx / limit, fy / limit
            self.wrench[:] = fx, fy, force
            self.torque[leg] *= 0.40
            self.torque[leg] -= self.linear_jacobian[:, columns].T @ self.wrench

    def place_feet(self, height: float, velocity_gain: float) -> None:
        rotation = self.data.xmat[self.trunk].reshape(3, 3)
        v = self.data.qvel
        x_push = max(-0.088, min(0.088, velocity_gain * float(v[0]) + 0.012 * float(v[4])))
        y_push = max(-0.047, min(0.047, velocity_gain * float(v[1]) - 0.011 * float(v[3])))
        c, s = 1.0, 0.0
        if self.recovery != "original":
            norm = hypot(rotation[0, 0], rotation[1, 0])
            if norm > 0.15:
                c, s = rotation[0, 0] / norm, rotation[1, 0] / norm
        for leg, (_, front, side) in enumerate(LEGS):
            # Use tilt and rate feedback to place feet relative to the translating chassis.
            spacer = HIP_SPACER if side > 0 else -HIP_SPACER
            width = side + spacer
            world_x = c * front - s * width + x_push
            world_y = s * front + c * width + y_push
            x = rotation[0, 0] * world_x + rotation[1, 0] * world_y - rotation[2, 0] * height - front
            y = rotation[0, 1] * world_x + rotation[1, 1] * world_y - rotation[2, 1] * height - side
            z = rotation[0, 2] * world_x + rotation[1, 2] * world_y - rotation[2, 2] * height
            if z > -0.085:
                continue
            depth = -sqrt(max(0.001, y * y + z * z - spacer * spacer))
            abd = max(-0.57, min(0.57, atan2(y, -z) - atan2(spacer, -depth)))
            cosine = (x * x + depth * depth - UPPER * UPPER - LOWER * LOWER) / (2 * UPPER * LOWER)
            knee = -acos(max(-0.92, min(0.96, cosine)))
            hip = atan2(-x, -depth) - atan2(LOWER * sin(knee), UPPER + LOWER * cos(knee))
            self.desired[leg] = abd, max(-1.05, min(2.03, hip)), knee

    def observe(self) -> None:
        xmat = self.data.xmat[self.trunk]
        pitch = atan2(xmat[2], xmat[8])
        delta = (pitch - self.pitch + pi) % (2 * pi) - pi
        self.angle += delta
        self.pitch = pitch
        self.max_angle = max(self.max_angle, self.angle)
        self.inverted |= xmat[8] < -0.90 and self.touchdown is None
        self.peak_rate = max(self.peak_rate, abs(float(self.data.qvel[4])))
        self.max_height = max(self.max_height, float(self.data.qpos[2]))
        foot_contacts: set[int] = set()
        for contact in self.data.contact.geom:
            first, second = contact
            if first == self.floor or second == self.floor:
                contact_geom = second if first == self.floor else first
                if contact_geom in self.feet:
                    foot_contacts.add(int(contact_geom))
                else:
                    self.body_strike = True
        self.foot_count = len(foot_contacts)
        self.supporting = tuple(index for index, foot in enumerate(self.feet) if foot in foot_contacts)
        if self.foot_count and self.touchdown is None:
            self.touchdown = float(self.data.time)
            self.touch_angle = self.angle
        stable = (
            self.foot_count >= 3
            and xmat[8] > 0.94
            and hypot(*self.data.qvel[:2]) < 0.31
            and abs(self.data.qvel[2]) < 0.22
            and np.linalg.norm(self.data.qvel[3:6]) < 1.5
        )
        self.stable_ticks = self.stable_ticks + 1 if stable else 0
        self.max_stable = max(self.max_stable, self.stable_ticks)

    def audit_substep(self) -> None:
        if self.substep_strike:
            return
        for first, second in self.data.contact.geom:
            if (first == self.floor and second not in self.foot_geoms) or (
                second == self.floor and first not in self.foot_geoms
            ):
                self.substep_strike = True
                return

    def metrics(self) -> dict:
        rotation = self.touch_angle
        return {
            "success": self.inverted
            and rotation is not None
            and abs(rotation - 2 * pi) < 0.66
            and not (self.body_strike or self.substep_strike)
            and self.stable_ticks >= round(0.24 / self.period),
            "touchdown_s": self.touchdown,
            "touchdown_rotation_deg": None if rotation is None else rotation * 180.0 / pi,
            "max_rotation_deg": self.max_angle * 180.0 / pi,
            "peak_pitch_rad_s": self.peak_rate,
            "peak_base_height_m": self.max_height,
            "stable_s": self.stable_ticks * self.period,
            "longest_stable_s": self.max_stable * self.period,
            "body_strike": self.body_strike,
            "substep_body_strike": self.substep_strike,
            "inverted_in_flight": bool(self.inverted),
        }
