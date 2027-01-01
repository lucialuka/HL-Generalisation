"""Pull an elastic shell through offset obstacles using a force-limited gripper."""

from dataclasses import dataclass

import mujoco
import numpy as np

from .scenes import appearance

START = -0.30
FINISH = 0.69
SHEET_LENGTH = 0.39
SHEET_WIDTH = 0.18


@dataclass(frozen=True)
class Material:
    friction: float = 0.40
    young: float = 180_000.0
    step_height: float = 0.085
    offset: float = 0.0
    clearance: float = 0.170


def cloth_mjcf(
    material: Material, dt: float, resolution: tuple[int, int], solver: str, iterations: int, tolerance: float
) -> str:
    rows, columns = resolution
    pins = " ".join(map(str, range((rows - 1) * columns, rows * columns)))
    spacing = f"{SHEET_LENGTH / (rows - 1)} {SHEET_WIDTH / (columns - 1)} 0.02"
    return f"""<mujoco model="Elastic sheet threading">
    <compiler angle="radian"/>
    <option timestep="{dt}" integrator="discrete" solver="{solver}" jacobian="sparse"
            iterations="{iterations}" tolerance="{tolerance}" cone="elliptic">
      <flag autoreset="disable"/>
    </option>
    {appearance("0.73 -1.02 0.75", "0.82 0.57 0 -0.25 0.36 0.90")}
    <default>
      <geom solref="0.005 1" solimp="0.92 0.98 0.004" friction="{material.friction} .003 .0002"/>
    </default>
    <worldbody>
      <geom name="table" type="plane" size="1.3 1.0 .03" material="deck"/>
      <geom name="lip" type="box" pos="-0.10 {material.offset} {material.step_height / 2}"
            size=".018 .125 {material.step_height / 2}" material="hazard"/>
      <geom name="guide-left" type="box" pos="0.055 .145 .04" size=".11 .024 .04"
            euler="0 0 .19" material="frame"/>
      <geom name="guide-right" type="box" pos="0.055 -.145 .04" size=".11 .024 .04"
            euler="0 0 -.19" material="frame"/>
      <geom name="roller" type="capsule" fromto=".215 -.151 .037 .215 .152 .056" size=".028"
            material="hazard"/>
      <geom name="ceiling" type="box" pos=".225 0 {material.clearance + 0.022}"
            size=".042 .164 .022" material="frame"/>
      <geom name="finish" type="box" pos=".269 0 .0005" size=".003 .21 .0005" material="accent"
            contype="0" conaffinity="0"/>
      <body name="carriage" pos="{START} 0 .122">
        <joint name="x" type="slide" axis="1 0 0" range="-.13 1.08" damping="1" armature=".01"/>
        <joint name="y" type="slide" axis="0 1 0" range="-.06 .06" damping="1" armature=".01"/>
        <joint name="z" type="slide" axis="0 0 1" range="-.044 .075" damping="1" armature=".01"/>
        <geom name="clamp" type="box" size=".013 .098 .009" mass=".35" material="frame"/>
        <flexcomp name="sheet" type="grid" count="{rows} {columns} 1" spacing="{spacing}"
                  pos="{-SHEET_LENGTH / 2} 0 -.007" dim="2" dof="full" mass=".071" radius=".0035"
                  rgba=".18 .73 .74 1">
          <elasticity elastic2d="both" young="{material.young}" poisson=".31" damping=".002"
                      thickness=".0024"/>
          <contact condim="3" friction="{material.friction} .002 .0001" solref=".005 1"
                   solimp=".92 .98 .004" selfcollide="auto"/>
          <pin id="{pins}"/>
        </flexcomp>
      </body>
    </worldbody>
    <actuator>
      <position name="carriage-x" joint="x" kp="850" kv="36" forcerange="-15 15"/>
      <position name="carriage-y" joint="y" kp="440" kv="21" forcerange="-9 9"/>
      <position name="carriage-z" joint="z" kp="460" kv="23" forcerange="-15 15"/>
    </actuator>
    </mujoco>"""


class Cloth:
    name = "cloth"
    duration = 5.8
    period = 0.01

    def __init__(
        self,
        material: Material = Material(),
        *,
        mode: str = "fixed",
        dt: float = 0.001,
        resolution: tuple[int, int] = (11, 5),
        speed: float = 0.28,
        lift: float = 0.045,
        elevation: float = 0.018,
        solver: str = "CG",
        iterations: int = 45,
        tolerance: float = 1e-8,
    ):
        self.xml = cloth_mjcf(material, dt, resolution, solver, iterations, tolerance)
        self.model = mujoco.MjModel.from_xml_string(self.xml)
        self.data = mujoco.MjData(self.model)
        initial = round(0.42 / dt)
        mujoco.mj_step(self.model, self.data, nstep=initial)
        self.data.time = 0.0
        self.mode = mode
        self.speed = speed
        self.lift = lift
        self.elevation = elevation
        self.phase = "pull"
        self.target = 0.0
        self.relief_until = 0.0
        self.relief_origin = 0.0
        self.stalled_ticks = 0
        self.reliefs = 0
        self.contacts = 0
        self.deepest_contact = 0.0
        self.max_strain = 0.0
        self.clear_s = None
        self.finished_ticks = 0
        self.contact_geoms: set[int] = set()
        self.edges = self.model.flex_edge.copy()
        self.rest = self.model.flexedge_length0.copy()
        self.qpos = self.data.qpos[:3]
        self.ctrl = self.data.ctrl

    def command(self) -> None:
        time = self.data.time
        x = self.qpos[0] + START
        lag = self.target - self.qpos[0]
        stalling = lag > 0.044 and self.data.qvel[0] < 0.042 and x < FINISH - 0.03
        self.stalled_ticks = self.stalled_ticks + 1 if stalling else 0
        if self.mode == "hybrid" and self.stalled_ticks >= 13 and time >= self.relief_until:
            self.relief_until = time + 0.37
            self.relief_origin = self.qpos[0]
            self.stalled_ticks = 0
            self.reliefs += 1
        if time < self.relief_until:
            self.phase = "unload and lift"
            self.target = max(0, self.relief_origin - 0.028)
            z = self.lift if x < 0.15 else 0.028
            self.ctrl[:] = self.target, min(self.reliefs % 2 * 0.030 - 0.015, 0.015), z
            return
        self.phase = "pull"
        speed = self.speed
        if self.mode in ("gain", "hybrid"):
            speed = max(speed * 0.20, speed - 2.5 * max(0, lag - 0.012))
        limit = self.qpos[0] + 0.078
        self.target = min(FINISH - START, self.target + speed * self.period, limit)
        z = self.elevation
        if self.mode == "hybrid":
            z = self.lift if -0.22 < x < 0.10 else 0.016
        self.ctrl[:] = self.target, 0.0, z

    def observe(self) -> None:
        points = self.data.flexvert_xpos
        strain = np.linalg.norm(points[self.edges[:, 1]] - points[self.edges[:, 0]], axis=1) / self.rest - 1.0
        self.max_strain = max(self.max_strain, float(strain.max()))
        contacts = self.data.contact
        if self.data.ncon:
            involved = (contacts.flex >= 0).any(axis=1)
            self.contacts = max(self.contacts, int(np.count_nonzero(involved)))
            if involved.any():
                self.deepest_contact = max(self.deepest_contact, float(-contacts.dist[involved].min()))
                self.contact_geoms.update(int(geom) for geom in contacts.geom[involved].flat if geom >= 0)
        clear = points[:, 0].min() >= 0.269 and self.qpos[0] + START > FINISH - 0.022
        self.finished_ticks = self.finished_ticks + 1 if clear else 0
        if self.finished_ticks >= 12 and self.clear_s is None:
            self.clear_s = float(self.data.time - 11 * self.period)

    def metrics(self) -> dict:
        end = float(self.data.flexvert_xpos[:, 0].min())
        return {
            "success": self.clear_s is not None and self.finished_ticks >= 12 and self.max_strain < 0.20,
            "clear_s": self.clear_s,
            "trailing_edge_m": end,
            "peak_stretch": self.max_strain,
            "peak_contacts": self.contacts,
            "penetration_m": self.deepest_contact,
            "contact_surfaces": [self.model.geom(geom).name for geom in sorted(self.contact_geoms)],
            "reliefs": self.reliefs,
        }
