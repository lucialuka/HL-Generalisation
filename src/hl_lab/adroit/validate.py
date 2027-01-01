"""Verify the complete hand before running closed-loop policies."""

import json
import platform
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter_ns

import mujoco
import numpy as np

from .contact import PenProbe
from .model import (
    ASSET_RELEASE,
    ASSET_REPO,
    FINGERS,
    HAND_JOINTS,
    ROBOTICS_VERSION,
    TASKS,
    details,
    hand_addresses,
    make,
    verify_assets,
)

SCHEMA = 1
AUDIT_SEEDS = (4100, 4101, 4102, 4103)
PROBE_TICKS = 64


def reset_pose(data, model) -> np.ndarray:
    result = data.qpos.copy()
    addresses = hand_addresses(model)
    bounds = np.array([model.joint(name).range for name in HAND_JOINTS])
    result[addresses] = bounds[:, 0] + 0.3 * np.diff(bounds, axis=1).ravel()
    return result


def kinematics(env) -> dict:
    model = env.model
    data = mujoco.MjData(model)
    data.qpos[:] = reset_pose(env.data, model)
    center = data.qpos.copy()
    addresses = hand_addresses(model)
    dofs = [int(model.joint(name).dofadr[0]) for name in HAND_JOINTS]
    sites = np.array([model.site(f"S_{code}tip").id for code in FINGERS])
    mujoco.mj_forward(model, data)
    jacobians = []
    for site in sites:
        jacobian = np.empty((3, model.nv))
        mujoco.mj_jacSite(model, data, jacobian, None, int(site))
        jacobians.append(jacobian[:, dofs])
    dt = 1e-6
    numeric = np.empty((len(sites), 3, len(addresses)))
    for index, address in enumerate(addresses):
        data.qpos[address] = center[address] + dt
        mujoco.mj_kinematics(model, data)
        high = data.site_xpos[sites].copy()
        data.qpos[address] = center[address] - dt
        mujoco.mj_kinematics(model, data)
        numeric[:, :, index] = (high - data.site_xpos[sites]) / (2 * dt)
        data.qpos[address] = center[address]
    errors = np.max(abs(np.asarray(jacobians) - numeric), axis=(1, 2))
    return {
        "passed": bool(errors.max() < 1e-7),
        "site_jacobian_max_abs_m_per_rad": dict(zip(FINGERS.values(), errors.tolist(), strict=True)),
    }


def dynamics(env) -> dict:
    model = env.model
    data = mujoco.MjData(model)
    data.qpos[:] = reset_pose(env.data, model)
    data.qvel[:] = np.linspace(-0.3, 0.3, model.nv)
    mujoco.mj_forward(model, data)
    mass = np.empty((model.nv, model.nv))
    mujoco.mj_fullM(model, data, mass)
    mujoco.mj_energyVel(model, data)
    symmetry = float(np.max(abs(mass - mass.T)))
    lower_eigenvalue = float(np.linalg.eigvalsh(mass)[0])
    kinetic = float(abs(data.energy[1] - 0.5 * data.qvel @ mass @ data.qvel))
    data.qvel[:] = 0
    lo, hi = model.actuator_ctrlrange.T
    center = 0.5 * (lo + hi)
    step = 0.05 * (hi - lo)
    data.ctrl[:] = center - step
    mujoco.mj_forward(model, data)
    minus = data.actuator_force.copy()
    data.ctrl[:] = center + step
    mujoco.mj_forward(model, data)
    slope = (data.actuator_force - minus) / (2 * step)
    force_error = float(np.max(abs(slope - model.actuator_gainprm[:, 0])))
    return {
        "passed": symmetry < 1e-12
        and lower_eigenvalue > 0
        and kinetic < 1e-12
        and force_error < 1e-9
        and float(slope.min()) > 0,
        "mass_matrix_max_asymmetry": symmetry,
        "mass_matrix_min_eigenvalue": lower_eigenvalue,
        "kinetic_energy_residual_j": kinetic,
        "actuator_gain_max_abs_error": force_error,
        "actuator_min_measured_gain": float(slope.min()),
    }


def validate_topology(task: str, env, observation: np.ndarray) -> dict:
    model = env.model
    spec = TASKS[task]
    inventory = details(model)
    checks = {
        "published_dimensions": (model.nq, model.nv, model.nu, observation.size)
        == (spec.nq, spec.nq, spec.nu, spec.observations),
        "five_articulated_fingertips": len({int(model.site(f"S_{code}tip").bodyid[0]) for code in FINGERS})
        == 5,
        "matching_joint_actuators": all(
            model.actuator(f"A_{name}").trnid[0] == model.joint(name).id for name in HAND_JOINTS
        ),
        "every_tip_has_a_visual_mesh_and_collision_capsule": all(
            model.geom(f"V_{code}distal").type[0] == mujoco.mjtGeom.mjGEOM_MESH
            and model.geom(f"C_{code}distal").type[0] == mujoco.mjtGeom.mjGEOM_CAPSULE
            and model.geom(f"C_{code}distal").contype[0] != 0
            for code in FINGERS
        ),
        "joint_limits_and_physical_inertias": bool(
            all(
                model.joint(name).limited[0] and np.diff(model.joint(name).range)[0] > 0
                for name in HAND_JOINTS
            )
            and (model.body_inertia[model.body_mass > 0] > 0).all()
        ),
        "benchmark_timing_and_tendons": model.opt.timestep == 0.002
        and env.frame_skip == 5
        and model.ntendon == 44,
        "visible_mesh_and_tactile_inventory": model.nmesh == 11
        and len(inventory["touch_zones"]) == (22 if task == "hammer" else 21),
        "no_object_welds": model.neq == 0,
    }
    return {"passed": all(checks.values()), "checks": checks, **inventory}


def wrapper_parity(env) -> dict:
    base = env.unwrapped
    model = base.model
    address = model.jnt_qposadr[model.actuator_trnid[:, 0]]
    rows = []
    max_delta = 0.0
    for seed in AUDIT_SEEDS:
        env.reset(seed=seed)
        direct = mujoco.MjData(model)
        mujoco.mj_copyData(direct, model, base.data)
        generator = np.random.default_rng(seed)
        start = np.clip((base.data.qpos[address] - base.act_mean) / base.act_rng, -1.0, 1.0)
        target = generator.uniform(-0.6, 0.6, size=model.nu)
        peak_contacts = 0
        durations = []
        for tick in range(PROBE_TICKS):
            blend = 0.5 - 0.5 * np.cos(np.pi * tick / (PROBE_TICKS - 1))
            action = np.asarray(start + blend * (target - start), dtype=env.action_space.dtype)
            obs, reward, _, _, _ = env.step(action)
            direct.ctrl[:] = base.act_mean + np.clip(action, -1, 1) * base.act_rng
            begun = perf_counter_ns()
            mujoco.mj_step(model, direct, nstep=base.frame_skip)
            mujoco.mj_rnePostConstraint(model, direct)
            durations.append((perf_counter_ns() - begun) / 1000.0)
            for name in ("qpos", "qvel", "sensordata"):
                max_delta = max(
                    max_delta, float(np.max(abs(getattr(direct, name) - getattr(base.data, name))))
                )
            if not np.isfinite(obs).all() or not np.isfinite(reward) or direct.time != base.data.time:
                raise RuntimeError(f"Nonfinite or mismatched ADROIT step at seed {seed}, tick {tick}")
            peak_contacts = max(peak_contacts, direct.ncon)
        rows.append(
            {
                "seed": seed,
                "ticks": PROBE_TICKS,
                "peak_contacts": peak_contacts,
                "native_tick_p99_us": float(np.percentile(durations, 99)),
                "warnings": int(direct.warning.number.sum()),
            }
        )
    return {
        "passed": max_delta < 1e-12 and not any(row["warnings"] for row in rows),
        "max_position_velocity_sensor_delta": max_delta,
        "runs": rows,
    }


def write_report(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(data, indent=2, allow_nan=False) + "\n"
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as staged:
        temporary = Path(staged.name)
    try:
        temporary.write_text(content, encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def require_commissioning(path: Path) -> None:
    report = json.loads(path.read_text())
    tasks = report.get("tasks", {})
    pins = report.get("dependencies", {})
    if (
        report.get("schema") != SCHEMA
        or report.get("passed") is not True
        or pins.get("mujoco") != mujoco.__version__
        or pins.get("gymnasium_robotics") != ROBOTICS_VERSION
        or set(tasks) != set(TASKS)
        or any(
            row.get("passed") is not True or row.get("assets", {}).get("passed") is not True
            for row in tasks.values()
        )
    ):
        raise ValueError("Run the full ADROIT commissioning successfully before evaluating controls")


def validate(path: Path) -> dict:
    results = {}
    for task, spec in TASKS.items():
        with make(task) as env:
            obs, _ = env.reset(seed=AUDIT_SEEDS[0])
            base = env.unwrapped
            row = {
                "environment": spec.env_id,
                "assets": verify_assets(task, Path(base.fullpath)),
                "topology": validate_topology(task, base, obs),
                "fingertip_kinematics": kinematics(base),
                "inertia_and_actuation": dynamics(base),
                "wrapper_parity": wrapper_parity(env),
            }
            if task == "pen":
                env.reset(seed=AUDIT_SEEDS[0])
                probe = PenProbe(base)
                row["free_fall"] = probe.gravity()
                row["fingertip_contact_and_refinement"] = probe.fingertips()
            row["passed"] = all(
                value.get("passed", True) for value in row.values() if isinstance(value, dict)
            )
            results[task] = row
            print(f"{spec.env_id} {'passed' if row['passed'] else 'requires review'}", flush=True)
    report = {
        "schema": SCHEMA,
        "passed": all(row["passed"] for row in results.values()),
        "dependencies": {
            "mujoco": mujoco.__version__,
            "gymnasium_robotics": ROBOTICS_VERSION,
            "platform": platform.platform(),
            "python": platform.python_version(),
        },
        "upstream": {"release": ASSET_RELEASE, "repository": ASSET_REPO},
        "tasks": results,
    }
    write_report(path, report)
    return report
