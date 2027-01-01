"""Reproduce the public Dex5s spin and fit a grip update from nominal contacts."""

import argparse
import hashlib
import json
import os
import platform
import runpy
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco as mj
import numpy as np

REVISION = "534a76f5f96d96003623579c8688f964e093af1e"
SHA256 = {
    "scene.npz": "04d32013c179d2f3272e0d4bb07e473465a25f9193ab30be94ae449903fd22cc",
    "eval.py": "9130a1f182bdc7e12cc4635c536236ebbe925ad14209e1d6a874ff2af6d86205",
    "365b.py": "03f54aafa3c4c2de609832a572a0e46242929403bbbad74af00d6ce09f8cab3b",
    "365b-thick.py": "856e02999b8ace66e52a9cb970f21fcc03d5f7cbc7e811b0c8d4696e3ff6c19e",
}
CALIBRATION_SEEDS = (21001, 21002, 21003, 21004)
CALIBRATION_SECONDS = 8
JOINTS = 22
JACOBIAN_RIDGE_M_PER_RAD = 0.006
MAX_CORRECTION_RAD = 0.075
NORMAL_FORCE_N = 0.005


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_scene(assets, thick=False):
    with np.load(assets / "scene.npz", allow_pickle=False) as scene:
        binary = scene["mjb_thick" if thick else "mjb"].tobytes()
        friction = scene["static"], scene["dynamic"], scene["speed"].item()
    model = mj.MjModel.from_binary_path("hand.mjb", {"hand.mjb": binary})
    (pen,) = np.flatnonzero(model.geom_bodyid == model.nbody - 1)
    return model, friction, pen


def fit_path(model, data, friction, pen, scorer, play, poses, seed):
    static, dynamic, speed = friction
    model.dof_frictionloss[:JOINTS] = static
    eye = scorer["drop"](model, data, seed)
    intro, loop = play(eye)
    if len(intro):
        raise ValueError("The released cycle must have an empty intro")
    cycle = [poses.index(tuple(pose)) for pose in loop]
    substeps = round(1 / (scorer["CONTROL_HZ"] * model.opt.timestep))
    ticks = CALIBRATION_SECONDS * scorer["CONTROL_HZ"]
    rows, phase, radial, position = [], [], [], []
    jacobian = np.zeros((3, model.nv))
    wrench = np.zeros(6)
    radius, half_length = model.geom_size[pen, :2]
    for tick in range(ticks):
        pose = cycle[tick % len(cycle)]
        data.ctrl[::2] = poses[pose]
        for _ in range(substeps):
            model.dof_frictionloss[:JOINTS] = dynamic + (static - dynamic) * np.exp(
                -((data.qvel[:JOINTS] / speed) ** 2)
            )
            mj.mj_step(model, data)
            shaft = scorer["axis"](data.qpos[JOINTS + 3 :])
            bottom = (
                data.qpos[JOINTS + 2]
                - radius * np.hypot(*shaft[:2])
                - half_length * abs(shaft[2])
            )
            if bottom <= 0 or data.warning.number.any():
                return None
            position.append(shaft[0] + 1j * shaft[1])
            if tick < scorer["CONTROL_HZ"]:
                continue
            contact_shaft = scorer["axis"](data.xquat[model.nbody - 1])
            for index, contact in enumerate(data.contact):
                if pen not in contact.geom or contact.efc_address < 0:
                    continue
                first, second = contact.geom
                finger = second if first == pen else first
                body = int(model.geom_bodyid[finger])
                if body == 0:
                    continue
                mj.mj_contactForce(model, data, index, wrench)
                if wrench[0] < NORMAL_FORCE_N:
                    continue
                outward = contact.frame[:3] * (1 if first == pen else -1)
                mj.mj_jac(model, data, jacobian, None, contact.pos, body)
                rows.append(outward @ jacobian[:, :JOINTS])
                phase.append(pose)
                radial.append(np.linalg.norm(np.cross(contact_shaft, outward)))
    line = np.asarray(position)
    turns = abs(np.imag(line[:-1].conj() * line[1:]).sum()) / (2 * np.pi)
    if turns < 2 or set(phase) != set(cycle):
        return None
    return np.array(rows), np.array(phase), np.array(radial), float(turns)


def solve_offsets(rows, phase, radial, radius_change, count, shared=False):
    # Linearized signed separation has gradient n^T J and radius derivative -|n x s|.
    groups = (
        [np.ones(len(rows), dtype=bool)]
        if shared
        else [phase == k for k in range(count)]
    )
    offsets = []
    for group in groups:
        jacobian = rows[group]
        rhs = radius_change * radial[group]
        gram = np.einsum("ij,ik->jk", jacobian, jacobian) / len(jacobian)
        offset = np.linalg.solve(
            gram + JACOBIAN_RIDGE_M_PER_RAD**2 * np.eye(JOINTS),
            np.einsum("ij,i->j", jacobian, rhs) / len(jacobian),
        )
        offsets.append(np.clip(offset, -MAX_CORRECTION_RAD, MAX_CORRECTION_RAD))
    return np.repeat(offsets, count, axis=0) if shared else np.asarray(offsets)


def write_policy(path, nominal, poses, offsets):
    relative = os.path.relpath(nominal, path.parent)
    path.write_text(
        '"""A frozen target correction preserving the released phase selection."""\n'
        "from pathlib import Path\n"
        "from runpy import run_path\n\n"
        f'nominal = run_path(str(Path(__file__).parent / {relative!r}))["play"]\n'
        f"targets = dict(zip({poses!r}, {(np.asarray(poses) + offsets).tolist()!r}))\n\n"
        "def play(eye):\n"
        "    intro, loop = nominal(eye)\n"
        "    return intro, [targets[tuple(pose)] for pose in loop]\n"
    )


def calibrate(assets, output):
    scorer = runpy.run_path(str(assets / "eval.py"))
    nominal = assets / "365b.py"
    play = runpy.run_path(str(nominal))["play"]
    poses = list(dict.fromkeys(map(tuple, play([0.0, 0.0, 0.0, 1.0, 0.0, 0.0])[1])))
    if len(poses) != 8:
        raise ValueError("Expected the eight distinct poses of the released policy")
    model, friction, pen = load_scene(assets)
    thick, _, thick_pen = load_scene(assets, thick=True)
    radius_change = thick.geom_size[thick_pen, 0] - model.geom_size[pen, 0]
    del thick
    data = mj.MjData(model)
    started = time.perf_counter()
    for seed in CALIBRATION_SEEDS:
        fit = fit_path(model, data, friction, pen, scorer, play, poses, seed)
        if fit is not None:
            break
    else:
        raise RuntimeError("No calibration seed retained two turns in eight seconds")
    rows, phase, radial, turns = fit
    result = {
        "seed": seed,
        "nominal_simulation_seconds": CALIBRATION_SECONDS,
        "nominal_turns": turns,
        "loaded_contacts_per_pose": np.bincount(phase).tolist(),
        "radius_change_mm": float(radius_change * 1000),
        "ridge_m_per_rad": JACOBIAN_RIDGE_M_PER_RAD,
        "max_correction_rad": MAX_CORRECTION_RAD,
        "minimum_normal_force_n": NORMAL_FORCE_N,
        "measured_contact_rollout_ms": (time.perf_counter() - started) * 1000,
        "policies": {},
    }
    for label, shared in (("geometry_shared", True), ("geometry_per_pose", False)):
        started = time.perf_counter()
        offset = solve_offsets(rows, phase, radial, radius_change, len(poses), shared)
        path = output / f"{label}.py"
        write_policy(path, nominal, poses, offset)
        residual = np.einsum("ij,ij->i", rows, offset[phase]) - radius_change * radial
        result["policies"][label] = {
            "file_sha256": digest(path),
            "rms_offset_rad": float(np.sqrt(np.mean(offset**2))),
            "predicted_contact_normal_rms_mm": float(
                1000 * np.sqrt(np.mean(residual**2))
            ),
            "solve_and_export_ms": (time.perf_counter() - started) * 1000,
        }
    return result


def evaluate_batch(job):
    label, assets, thick, player, seeds = job
    scorer = runpy.run_path(str(assets / "eval.py"))
    model, friction, _ = load_scene(assets, thick)
    data = mj.MjData(model)
    rows = []
    for seed in seeds:
        passed, turns = scorer["evaluate"](model, data, friction, player, seed, None)
        rows.append({"seed": seed, "passed": passed, "effective_turns": float(turns)})
    return label, rows


def run(args):
    if (mj.__version__, np.__version__) != ("3.15.0", "2.2.6"):
        raise ValueError(
            "Use the released evaluator versions, MuJoCo 3.15.0 and NumPy 2.2.6"
        )
    if set(range(args.seed, args.seed + args.trials)).intersection(CALIBRATION_SEEDS):
        raise ValueError("Evaluation drops must be outside the calibration seeds")
    for file, expected in SHA256.items():
        if digest(args.assets / file) != expected:
            raise ValueError(f"Unexpected released file content for {file}")
    args.output.mkdir(parents=True, exist_ok=False)
    calibration = calibrate(args.assets, args.output)
    print(json.dumps(calibration, indent=2), flush=True)
    cases = (
        ("nominal", False, args.assets / "365b.py"),
        ("thick_frozen", True, args.assets / "365b.py"),
        ("thick_released", True, args.assets / "365b-thick.py"),
        ("geometry_shared", True, args.output / "geometry_shared.py"),
        ("geometry_per_pose", True, args.output / "geometry_per_pose.py"),
    )
    seeds = list(range(args.seed, args.seed + args.trials))
    jobs = [
        (label, args.assets, thick, player, seeds[lo : lo + 8])
        for lo in range(0, args.trials, 8)
        for label, thick, player in cases
    ]
    result = {
        "release": REVISION,
        "source_sha256": SHA256,
        "mujoco": mj.__version__,
        "numpy": np.__version__,
        "host": platform.platform(),
        "calibration": calibration,
        "first_seed": args.seed,
        "trials": args.trials,
        "results": {label: [] for label, _, _ in cases},
    }
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for label, rows in pool.map(evaluate_batch, jobs):
            result["results"][label].extend(rows)
            print(label, rows[-1]["seed"], sum(r["passed"] for r in rows), flush=True)
    (args.output / "report.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=845230)
    parser.add_argument("--trials", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.seed < 0 or args.trials < 1 or args.workers < 1:
        parser.error("Choose a nonnegative seed and positive trial and worker counts")
    run(args)


if __name__ == "__main__":
    main()
