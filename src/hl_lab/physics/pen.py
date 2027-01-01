"""Benchtop spin-and-catch fixture for a free rigid pen."""

from dataclasses import dataclass
from math import acos, atan2, cos, pi, sin

import mujoco
import numpy as np

from .scenes import appearance

PEN_Z = 0.147
PEN_RADIUS = 0.0058
PAD_RADIUS = 0.0085
FINGER_BASE = np.array([0.091, -0.064])
PROXIMAL = 0.050
DISTAL = 0.046
FINGERS = (("index", 0.0), ("middle", pi), ("ring", pi / 2), ("little", -pi / 2))
CATCH = (
    ("left-lower", -0.021, -1),
    ("left-upper", -0.021, 1),
    ("right-lower", 0.021, -1),
    ("right-upper", 0.021, 1),
)


@dataclass(frozen=True)
class PenSpec:
    mass: float = 0.014
    length: float = 0.146
    pad_friction: float = 0.55
    yaw: float = 0.0
    shift: float = 0.0


def rotation(yaw: float) -> np.ndarray:
    c, s = cos(yaw), sin(yaw)
    return np.array([[c, -s], [s, c]])


def finger_xml(name: str, yaw: float, drop: float) -> str:
    x, y = rotation(yaw) @ FINGER_BASE
    return f"""
    <body name="{name}" pos="{x} {y} {PEN_Z - drop}" euler="0 0 {yaw}">
      <joint name="{name}-base" axis="0 0 1" range="-3.10 3.10" damping=".014" armature=".00018"/>
      <geom type="capsule" fromto="0 0 0 {PROXIMAL} 0 0" size=".0065" mass=".038" material="frame"/>
      <body name="{name}-tip" pos="{PROXIMAL} 0 0">
        <joint name="{name}-distal" axis="0 0 1" range=".1 2.90" damping=".014" armature=".00012"/>
        <geom type="capsule" fromto="0 0 0 {DISTAL} 0 0" size=".0060" mass=".025" material="frame"/>
        <body name="{name}-flexure" pos="{DISTAL} 0 {drop}">
          <joint name="{name}-flexure" type="slide" axis="0 0 1" range="-.019 .001" damping=".22" armature=".003"/>
          <geom type="capsule" fromto="0 0 {-0.55 * drop} 0 0 0" size=".0035" mass=".007" material="frame"/>
          <geom name="{name}-pad" type="sphere" size="{PAD_RADIUS}" mass=".010" material="accent" condim="3"/>
        </body>
      </body>
    </body>"""


def pen_mjcf(spec: PenSpec, dt: float) -> str:
    half = spec.length / 2 - PEN_RADIUS
    fingers = "\n".join(
        finger_xml(name, yaw, 0.022 + 0.014 * (index // 2)) for index, (name, yaw) in enumerate(FINGERS)
    )
    drivers = "\n".join(
        f"""
      <position name="{name}-base" joint="{name}-base" kp="6.8" kv=".086" forcerange="-.44 .44"/>
      <position name="{name}-distal" joint="{name}-distal" kp="5.1" kv=".072" forcerange="-.34 .34"/>
      <position name="{name}-flexure" joint="{name}-flexure" kp="380" kv="2.0" forcerange="-6 6"/>"""
        for name, _ in FINGERS
    )
    jaws = "\n".join(
        f"""
      <body name="{label}" pos="{x} 0 {PEN_Z + 0.031 * sign}">
        <joint name="{label}" type="slide" axis="0 0 {-sign}" range="-.001 .0235" damping=".3" armature=".002"/>
        <geom name="{label}-near" type="sphere" pos="0 -.0078 0" size=".0083" mass=".0135"
              material="hazard" friction=".86 .001 .00012" priority="1"/>
        <geom name="{label}-far" type="sphere" pos="0 .0078 0" size=".0083" mass=".0135"
              material="hazard" friction=".86 .001 .00012" priority="1"/>
      </body>"""
        for label, x, sign in CATCH
    )
    jaw_drivers = "\n".join(
        f'<position name="{label}" joint="{label}" kp="390" kv="3.3" forcerange="-4.9 4.9"/>'
        for label, _, _ in CATCH
    )
    return f"""<mujoco model="Benchtop pen spin-and-catch fixture">
    <compiler angle="radian"/>
    <option timestep="{dt}" integrator="implicitfast" solver="Newton" iterations="42"
            tolerance="1e-9" cone="elliptic"><flag autoreset="disable"/></option>
    {appearance("0.31 -0.48 0.44", ".84 .54 0 -.25 .38 .89")}
    <default>
      <geom friction="{spec.pad_friction} .00036 .00009" condim="4" solref=".004 1"
            solimp=".93 .99 .0008"/>
    </default>
    <worldbody>
      <geom name="floor" type="plane" size=".7 .7 .01" material="deck"/>
      <geom name="palm" type="box" pos="0 0 .085" size=".115 .089 .010" material="frame"/>
      <body name="pen" pos="{spec.shift} 0 {PEN_Z}" euler="0 0 {spec.yaw}">
        <freejoint name="free-pen"/>
        <geom name="shaft" type="capsule" fromto="{-half} 0 0 {half} 0 0" size="{PEN_RADIUS}"
              mass="{spec.mass}" rgba=".86 .61 .23 1"/>
        <geom name="nib" type="sphere" size="{PEN_RADIUS * 0.96}" pos="{half + 0.001} 0 0"
              mass="0" rgba=".93 .94 .97 1" contype="0" conaffinity="0"/>
      </body>
      <geom name="support-stalk" type="capsule" fromto="0 0 .103 0 0 .130" size=".0065" material="frame"/>
      <geom name="thumb-pad" type="sphere" pos="0 0 {PEN_Z - PAD_RADIUS - PEN_RADIUS + 0.0003}"
            size="{PAD_RADIUS}" material="accent"/>
      <geom type="box" pos="0 .120 .150" size=".028 .010 .055" material="frame"/>
      <geom type="box" pos="0 .056 .205" size=".030 .074 .009" material="frame"/>
      <body name="grip-flexure" pos="0 0 {PEN_Z + PAD_RADIUS + PEN_RADIUS + 0.0001}">
        <joint name="grip" type="slide" axis="0 0 1" range="-.009 .009" damping=".4" armature=".001"/>
        <geom name="grip-pad" type="sphere" size="{PAD_RADIUS}" mass=".033" material="accent"/>
        <geom type="capsule" fromto="0 0 0 0 0 .024" size=".0045" mass=".012" material="frame"/>
      </body>
      {fingers}
      {jaws}
    </worldbody>
    <actuator>
      <position name="grip" joint="grip" kp="245" kv="4.5" forcerange="-2.4 2.4"/>
      {drivers}
      {jaw_drivers}
    </actuator>
    </mujoco>"""


def finger_angles(target: np.ndarray, frame: np.ndarray) -> tuple[float, float]:
    x, y = frame.T @ target - FINGER_BASE
    c = (x * x + y * y - PROXIMAL * PROXIMAL - DISTAL * DISTAL) / (2 * PROXIMAL * DISTAL)
    bend = acos(max(-0.95, min(0.96, c)))
    base = atan2(y, x) - atan2(DISTAL * sin(bend), PROXIMAL + DISTAL * cos(bend))
    return (base + pi) % (2 * pi) - pi, bend


class Pen:
    name = "pen"
    duration = 2.24
    period = 0.004

    def __init__(
        self,
        spec: PenSpec = PenSpec(),
        *,
        mode: str = "fixed",
        dt: float = 0.001,
        push: float = 0.0145,
        push_rate: float = 8.0,
        brake_lead: float = 0.024,
        transfer: str = "independent",
        pinch: float = 0.0011,
    ):
        self.xml = pen_mjcf(spec, dt)
        self.model = mujoco.MjModel.from_xml_string(self.xml)
        self.data = mujoco.MjData(self.model)
        self.pen = self.model.body("pen").id
        self.shaft = self.model.geom("shaft").id
        self.grasp = {self.model.geom(name).id for name in ("thumb-pad", "grip-pad")}
        self.pads = [self.model.geom(f"{name}-pad").id for name, _ in FINGERS]
        self.pushers = set(self.pads)
        self.upper_catch = {
            self.model.geom(f"{name}-{edge}").id
            for name, _, sign in CATCH
            if sign > 0
            for edge in ("near", "far")
        }
        self.lower_catch = {
            self.model.geom(f"{name}-{edge}").id
            for name, _, sign in CATCH
            if sign < 0
            for edge in ("near", "far")
        }
        hand_end = 1 + 3 * len(FINGERS)
        self.fingers = self.data.ctrl[1:hand_end].reshape(-1, 3)
        self.jaws = self.data.ctrl[hand_end:]
        self.mode = mode
        self.push = push
        self.push_rate = push_rate
        self.brake_lead = brake_lead
        self.transfer = transfer
        self.pinch = pinch
        self.arm = spec.length * 0.36
        self.frames = np.array([rotation(yaw) for _, yaw in FINGERS])
        self.bearings = self.frames @ FINGER_BASE
        self.pair_bases = tuple(tuple(bearing) for bearing in self.bearings.tolist())
        ready = np.array([0.085, -0.042])
        self.home = np.array([(*finger_angles(ready, np.eye(2)), -0.018)] * len(FINGERS))
        self.qpos = self.data.qpos[:3]
        self.phase = "grasp"
        self.last_yaw = spec.yaw
        self.initial_yaw = spec.yaw
        self.angle = 0.0
        self.spin_origin: float | None = None
        self.max_angle = 0.0
        self.peak_rate = 0.0
        self.grasp_count = 0
        self.touches = 0
        self.substep_touches = 0
        self.audit_seen = False
        self.contact_force = np.empty(6)
        self.peak_finger_force = 0.0
        self.substep_drop = False
        self.fell = False
        self.catch_ticks = 0
        self.catch_time = None
        self.caught_contacts = 0
        self.peak_drift = 0.0
        self.active: int | None = None
        self.passes = 0
        self.braking = False
        self.place(-0.003)
        self.data.qpos[7:] = self.data.ctrl
        mujoco.mj_forward(self.model, self.data)

    def place(self, grip: float) -> None:
        self.data.ctrl[0] = grip
        self.fingers[:] = self.home
        self.jaws[:] = 0.022 if self.braking else -0.0005

    def rotate_with_fingers(self, scheduled: float, angular_speed: float) -> None:
        yaw = scheduled if self.mode == "fixed" else self.last_yaw
        center = self.qpos[:2] if self.mode != "fixed" else np.zeros(2)
        actual_direction = np.array([cos(yaw), sin(yaw)])
        actual_tangent = np.array([-actual_direction[1], actual_direction[0]])
        if self.transfer == "reach":
            approach = self.arm * actual_direction - 0.020 * actual_tangent
            ax, ay = map(float, approach)
            cx, cy = map(float, center)
            scores = []
            for bx, by in self.pair_bases:
                dx, dy = ax - bx, ay - by
                # The opposed bases are symmetric. The worst reach omits the common center norm.
                scores.append(-(dx * dx + dy * dy + 2 * abs(cx * dx + cy * dy)))
            margin = 0.00027
        else:
            angle = scheduled if self.mode != "hybrid" else yaw
            scores = self.bearings @ np.array([cos(angle), sin(angle)])
            margin = 0.011
        index = int(np.argmax(scores))
        if self.active is not None and scores[index] - scores[self.active] < margin:
            index = self.active
        if index != self.active:
            self.active = index
            self.passes += 1
        opposite = index ^ 1
        self.phase = f"{FINGERS[index][0]} and {FINGERS[opposite][0]} pass"
        speed = min(self.push_rate, max(0.0, angular_speed))
        lead = 0.019 * speed
        direction = np.array([cos(yaw + lead), sin(yaw + lead)])
        tangent = np.array([-direction[1], direction[0]])
        paired = self.transfer != "independent"
        self.place(-self.pinch if paired else -0.0004)
        readiness = []
        for finger, sign in ((index, 1), (opposite, -1)):
            relative = sign * (self.data.geom_xpos[self.pads[finger], :2] - center)
            behind = -float(relative @ actual_tangent)
            reach = float(relative @ actual_direction)
            aligned = 0.003 < behind < 0.029 and abs(reach - self.arm) < 0.021
            readiness.append((finger, sign, aligned))
        both_ready = all(item[2] for item in readiness)
        for finger, sign, aligned in readiness:
            press = both_ready if paired else aligned
            offset = 0.023 - self.push if press else 0.020
            target = center + sign * (self.arm * direction - offset * tangent)
            self.fingers[finger, :2] = finger_angles(target, self.frames[finger])
            if press:
                self.fingers[finger, 2] = 0.0005

    def command(self) -> None:
        t = self.data.time
        angular_speed = float(self.data.qvel[5])
        ready = 0.22 if self.transfer == "centered" else 0.13
        if t < ready:
            self.place(-0.003)
            if self.transfer == "centered" and t < 0.15:
                self.phase = "align pen"
                self.jaws[:] = 0.0205
            else:
                self.phase = "grasp"
            return
        if self.spin_origin is None:
            self.spin_origin = self.angle if self.transfer == "centered" else 0.0
        progress = self.angle - self.spin_origin
        scheduled = self.push_rate * max(0.0, t - ready - 0.055)
        if self.mode == "fixed":
            self.braking |= scheduled >= 2 * pi - 0.35
        else:
            measured = self.initial_yaw + self.angle if self.transfer == "reach" else progress
            self.braking |= progress > 4.7 and measured + self.brake_lead * max(0, angular_speed) > 2 * pi
        if self.braking:
            self.phase = "catch"
            self.place(-0.0025)
        elif self.mode == "hybrid" and angular_speed > self.push_rate * 0.81 and progress > 0.25:
            self.phase = "coast"
            preload = 0.00165
            if self.transfer != "independent":
                c, s = cos(self.last_yaw), sin(self.last_yaw)
                cross = self.qpos[1] * c - self.qpos[0] * s
                if self.transfer == "reach":
                    cross += 0.032 * (self.data.qvel[1] * c - self.data.qvel[0] * s)
                preload -= min(0.0045, max(0.0, abs(cross) - 0.0012) * 0.44)
            self.place(preload)
        else:
            self.rotate_with_fingers(scheduled, angular_speed)

    def observe(self) -> None:
        axis = self.data.xmat[self.pen].reshape(3, 3)[:, 0]
        yaw = atan2(axis[1], axis[0])
        self.angle += (yaw - self.last_yaw + pi) % (2 * pi) - pi
        self.last_yaw = yaw
        self.max_angle = max(self.max_angle, self.angle)
        omega = abs(float(self.data.qvel[5]))
        self.peak_rate = max(self.peak_rate, omega)
        displacement = float(np.linalg.norm(self.qpos[:2]))
        self.peak_drift = max(self.peak_drift, displacement)
        contacts = {
            int(b if a == self.shaft else a) for a, b in self.data.contact.geom if self.shaft in (a, b)
        }
        self.grasp_count = len(self.grasp & contacts)
        self.touches += len(self.pushers & contacts)
        upper = len(self.upper_catch & contacts)
        lower = len(self.lower_catch & contacts)
        caught_contacts = upper + lower
        self.caught_contacts = max(self.caught_contacts, caught_contacts)
        self.fell |= self.qpos[2] < PEN_Z - 0.018 or displacement > 0.060
        held = upper > 0 and lower > 0 and omega < 0.85 and abs(axis[2]) < 0.30 and displacement < 0.023
        self.catch_ticks = self.catch_ticks + 1 if held and self.braking else 0
        if self.catch_ticks >= 30 and self.catch_time is None:
            self.catch_time = float(self.data.time - 29 * self.period)

    def metrics(self) -> dict:
        progress = self.angle - (self.spin_origin or 0.0)
        contacts = self.substep_touches if self.audit_seen else self.touches
        return {
            "success": 5.90 <= progress <= 7.05
            and self.catch_ticks >= 30
            and not (self.fell or self.substep_drop)
            and contacts > 0,
            "rotation_deg": progress * 180 / pi,
            "max_rotation_deg": (self.max_angle - (self.spin_origin or 0.0)) * 180 / pi,
            "peak_yaw_rad_s": self.peak_rate,
            "peak_center_drift_m": self.peak_drift,
            "finger_contact_ticks": self.touches,
            "loaded_finger_contact_substeps": self.substep_touches,
            "peak_finger_force_n": self.peak_finger_force,
            "finger_passes": self.passes,
            "catch_pads": self.caught_contacts,
            "catch_s": self.catch_time,
            "retained_s": self.catch_ticks * self.period,
            "dropped": bool(self.fell),
            "substep_drop": bool(self.substep_drop),
        }

    def audit_substep(self) -> None:
        self.audit_seen = True
        x, y, z = self.qpos
        self.substep_drop |= z < PEN_Z - 0.018 or x * x + y * y > 0.060**2
        loaded = False
        for index, (first, second) in enumerate(self.data.contact.geom):
            if (first == self.shaft and second in self.pushers) or (
                second == self.shaft and first in self.pushers
            ):
                mujoco.mj_contactForce(self.model, self.data, index, self.contact_force)
                normal = float(self.contact_force[0])
                loaded |= normal > 0.0001
                self.peak_finger_force = max(self.peak_finger_force, normal)
        self.substep_touches += loaded
