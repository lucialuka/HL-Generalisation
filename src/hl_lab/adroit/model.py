"""Load the canonical Farama DAPG scenes and describe their compiled models."""

import hashlib
import json
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from xml.etree import ElementTree

import gymnasium as gym
import gymnasium_robotics
import mujoco
import numpy as np

ROBOTICS_VERSION = "1.4.3"
MUJOCO_VERSION = "4.2.0"
ASSET_RELEASE = "https://pypi.org/project/gymnasium-robotics/1.4.3/"
ASSET_REPO = (
    "https://github.com/Farama-Foundation/Gymnasium-Robotics/tree/v1.4.3/gymnasium_robotics/envs/assets"
)
FINGERS = {"ff": "index", "mf": "middle", "rf": "ring", "lf": "little", "th": "thumb"}
JOINT_GROUPS = {
    "wrist": ("WRJ1", "WRJ0"),
    **{
        label: tuple(f"{code.upper()}J{index}" for index in reversed(range(5 if code in ("lf", "th") else 4)))
        for code, label in FINGERS.items()
    },
}
HAND_JOINTS = tuple(joint for joints in JOINT_GROUPS.values() for joint in joints)
MANIFEST = Path(__file__).with_name("asset_manifest.json")


@dataclass(frozen=True)
class TaskSpec:
    label: str
    nq: int
    nu: int
    observations: int

    @property
    def env_id(self) -> str:
        return f"AdroitHand{self.label}-v2"

    @property
    def xml(self) -> str:
        return f"adroit_{self.label.lower()}.xml"


TASKS = {
    "pen": TaskSpec("Pen", 30, 24, 45),
    "door": TaskSpec("Door", 30, 28, 39),
    "hammer": TaskSpec("Hammer", 33, 26, 46),
    "relocate": TaskSpec("Relocate", 36, 30, 39),
}


def make(task: str, *, sparse: bool = False) -> gym.Env:
    if version("gymnasium-robotics") != ROBOTICS_VERSION or mujoco.__version__ != MUJOCO_VERSION:
        raise ValueError(
            f"Install Gymnasium-Robotics {ROBOTICS_VERSION} and MuJoCo {MUJOCO_VERSION} for ADROIT"
        )
    gym.register_envs(gymnasium_robotics)
    spec = TASKS[task]
    env_id = f"AdroitHand{spec.label}Sparse-v2" if sparse else spec.env_id
    return gym.make(env_id)


def asset_hashes(scene: Path) -> dict[str, str]:
    """Hash the XML include closure, referenced meshes and textures, and asset license."""
    root = scene.resolve().parent
    assets = {root.parent / "LICENSE.md"}
    documents: dict[Path, ElementTree.Element] = {}
    pending = [scene.resolve()]
    while pending:
        path = pending.pop()
        if path in documents:
            continue
        document = ElementTree.parse(path).getroot()
        documents[path] = document
        for include in document.iter("include"):
            pending.append((root / include.attrib["file"]).resolve())
    directories = {"mesh": root, "texture": root}
    for document in documents.values():
        for compiler in document.iter("compiler"):
            for kind in directories:
                if f"{kind}dir" in compiler.attrib:
                    directories[kind] = root / compiler.attrib[f"{kind}dir"]
    for document in documents.values():
        for kind, directory in directories.items():
            assets.update(
                directory / item.attrib["file"] for item in document.iter(kind) if "file" in item.attrib
            )
    assets.update(documents)
    return {
        path.resolve().relative_to(root.parent).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(assets)
    }


def hand_addresses(model: mujoco.MjModel) -> np.ndarray:
    return np.array([model.joint(name).qposadr[0] for name in HAND_JOINTS])


def verify_assets(task: str, scene: Path) -> dict:
    known = json.loads(MANIFEST.read_text())
    expected = {name: known["files"][name] for name in known["scenes"][task]}
    measured = asset_hashes(scene)
    return {"passed": expected == measured, "files": measured, "pinned_wheel_sha256": known["wheel_sha256"]}


def details(model: mujoco.MjModel) -> dict:
    groups = {}
    for label, names in JOINT_GROUPS.items():
        groups[label] = [
            {
                "name": name,
                "body": model.body(model.joint(name).bodyid[0]).name,
                "axis": model.joint(name).axis.tolist(),
                "limits_rad": model.joint(name).range.tolist(),
                "actuator": f"A_{name}",
                "control_range_rad": model.actuator(f"A_{name}").ctrlrange.tolist(),
                "motor_gain": float(model.actuator(f"A_{name}").gainprm[0]),
            }
            for name in names
        ]
    mesh_type = mujoco.mjtGeom.mjGEOM_MESH
    touch_type = mujoco.mjtSensor.mjSENS_TOUCH
    return {
        "coordinates": model.nq,
        "velocity_dofs": model.nv,
        "rigid_bodies": model.nbody,
        "geoms": model.ngeom,
        "visual_mesh_instances": int(np.count_nonzero(model.geom_type == mesh_type)),
        "mesh_assets": [model.mesh(index).name for index in range(model.nmesh)],
        "actuators": model.nu,
        "actuator_names": [model.actuator(index).name for index in range(model.nu)],
        "tendons": [model.tendon(index).name for index in range(model.ntendon)],
        "sensors": model.nsensor,
        "touch_zones": [
            model.sensor(index).name
            for index in range(model.nsensor)
            if model.sensor_type[index] == touch_type
        ],
        "explicit_collision_pairs": model.npair,
        "equality_constraints": model.neq,
        "hand_joint_groups": groups,
        "sim_timestep_s": model.opt.timestep,
        "gravity_m_s2": model.opt.gravity.tolist(),
        "solver": mujoco.mjtSolver(int(model.opt.solver)).name,
        "integrator": mujoco.mjtIntegrator(int(model.opt.integrator)).name,
    }
