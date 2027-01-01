"""Commission the published PoMDAR scenes through the stock scene template."""

import ast
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import mujoco
import numpy as np

from .validate import write_report

TASK_COUNT = 17
NATIVE_STEPS = 384
SOURCE = "https://github.com/srl-ethz/pomdar_benchmark"


def scene_template(launcher: Path) -> str:
    for node in ast.parse(launcher.read_text()).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "SCENE_TEMPLATE" for target in node.targets
        ):
            return ast.literal_eval(node.value)
    raise ValueError(f"Cannot locate the scene template in {launcher}")


def compile_scene(sim: Path, template: str, fixture: Path) -> mujoco.MjModel:
    with NamedTemporaryFile(mode="w", suffix=".xml", dir=sim) as scene:
        scene.write(template.format(task_rel=fixture.relative_to(sim).as_posix()))
        scene.flush()
        return mujoco.MjModel.from_xml_path(scene.name)


def hand_bodies(model: mujoco.MjModel) -> np.ndarray:
    hand = {model.body("root").id}
    for body, parent in enumerate(model.body_parentid):
        if int(parent) in hand:
            hand.add(body)
    return np.array(sorted(hand))


def fixture_actuation(model: mujoco.MjModel, hand: np.ndarray) -> tuple[np.ndarray, int]:
    joint_drives = np.flatnonzero(model.actuator_trntype == mujoco.mjtTrn.mjTRN_JOINT)
    bodies = model.jnt_bodyid[model.actuator_trnid[joint_drives, 0]]
    hand_drives = joint_drives[np.isin(bodies, hand)]
    welded = np.flatnonzero(model.eq_type == mujoco.mjtEq.mjEQ_WELD)
    expected = {model.body("root").id, model.body("hand_mocap").id}
    base_welds = sum({model.eq_obj1id[i], model.eq_obj2id[i]} == expected for i in welded)
    return hand_drives, base_welds


def exercise(model: mujoco.MjModel, hand: np.ndarray, drives: np.ndarray) -> tuple[np.ndarray, dict]:
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    low, high = model.actuator_ctrlrange[drives].T
    positions = model.jnt_qposadr[model.actuator_trnid[drives, 0]]
    neutral = data.qpos[positions].copy()
    offsets = np.linspace(0.0, 2 * np.pi, len(drives), endpoint=False)
    peak_hand_fixture_contacts, peak_contacts = 0, 0
    peak_normal, movement = 0.0, 0.0
    fixture_bodies = np.arange(model.nbody)
    table_id = model.body("table_body").id
    fixture_bodies = fixture_bodies[(fixture_bodies > 0) & (fixture_bodies < table_id)]
    fixture_bodies = fixture_bodies[~np.isin(fixture_bodies, hand)]
    force = np.empty(6)
    for tick in range(NATIVE_STEPS):
        envelope = 0.12 * np.sin(np.pi * tick / (NATIVE_STEPS - 1)) ** 2
        command = neutral + envelope * (high - low) * np.sin(tick / 35 + offsets)
        data.ctrl[drives] = np.clip(command, low, high)
        mujoco.mj_step(model, data)
        movement = max(movement, float(np.max(abs(data.qpos[positions] - neutral))))
        peak_contacts = max(peak_contacts, data.ncon)
        if data.ncon:
            pairs = model.geom_bodyid[data.contact.geom]
            is_hand = np.isin(pairs, hand)
            is_fixture = np.isin(pairs, fixture_bodies)
            count = np.count_nonzero(np.any(is_hand, axis=1) & np.any(is_fixture, axis=1))
            peak_hand_fixture_contacts = max(peak_hand_fixture_contacts, int(count))
            for index in range(data.ncon):
                mujoco.mj_contactForce(model, data, index, force)
                peak_normal = max(peak_normal, float(force[0]))
    mass = np.empty((model.nv, model.nv))
    mujoco.mj_forward(model, data)
    mujoco.mj_fullM(model, data, mass)
    minimum_inertia = float(np.linalg.eigvalsh(mass)[0])
    state = np.concatenate((data.qpos, data.qvel))
    values = {
        "all_finite": bool(np.isfinite(state).all() and np.isfinite(peak_normal)),
        "minimum_mass_eigenvalue": minimum_inertia,
        "maximum_actuated_joint_change_rad": movement,
        "peak_contact_pairs": peak_contacts,
        "peak_hand_fixture_contact_pairs": peak_hand_fixture_contacts,
        "peak_normal_force_n": peak_normal,
        "simulated_seconds": data.time,
        "warnings": int(data.warning.number.sum()),
    }
    return state, values


def commission(root: Path, output: Path) -> dict:
    sim = root / "sim"
    launcher = sim / "launch_mujoco_orca.py"
    template = scene_template(launcher)
    fixtures = sorted((sim / "tasks").glob("*.xml"))
    if len(fixtures) != TASK_COUNT:
        raise ValueError(f"Expected {TASK_COUNT} released fixture files under {sim / 'tasks'}")
    release_file = root.parent / "revision.json"
    revision = json.loads(release_file.read_text()).get("commit") if release_file.is_file() else None
    rows = []
    for fixture in fixtures:
        model = compile_scene(sim, template, fixture)
        hand = hand_bodies(model)
        drives, base_welds = fixture_actuation(model, hand)
        reference, quantities = exercise(model, hand, drives)
        repeat, _ = exercise(model, hand, drives)
        delta = float(np.max(abs(reference - repeat)))
        passed = (
            len(drives) == 16
            and base_welds == 1
            and quantities["all_finite"]
            and quantities["minimum_mass_eigenvalue"] > 0
            and quantities["maximum_actuated_joint_change_rad"] > 1e-3
            and quantities["warnings"] == 0
            and delta < 1e-12
        )
        rows.append(
            {
                "fixture": fixture.stem,
                "sha256": hashlib.sha256(fixture.read_bytes()).hexdigest(),
                "native_timestep_s": model.opt.timestep,
                "step_count": NATIVE_STEPS,
                "actuators": model.nu,
                "hand_actuators": len(drives),
                "mesh_count": model.nmesh,
                "base_welds": base_welds,
                "fixture_equalities": model.neq - base_welds,
                **quantities,
                "repeated_final_state_max_delta": delta,
                "passed": bool(passed),
            }
        )
        print(f"{fixture.stem} {'passed' if passed else 'failed'}", flush=True)
    result = {
        "scope": "published fixed-hand PoMDAR simulation bundle physics commissioning",
        "upstream": SOURCE,
        "upstream_commit": revision,
        "launcher_sha256": hashlib.sha256(launcher.read_bytes()).hexdigest(),
        "engine": mujoco.__version__,
        "fixture_files": len(fixtures),
        "passed": all(row["passed"] for row in rows),
        "fixtures": rows,
    }
    write_report(output, result)
    return result
