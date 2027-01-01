"""Compare fixed and geometry-aligned demonstration controls on DexJoCo v1.1."""

import argparse
import hashlib
import importlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np

TEST_SEEDS = tuple(range(7301, 7321))
METHODS = ("fixed", "translation", "rigid")
ARM_WIDTH = 23


@dataclass(frozen=True)
class Demonstration:
    index: int
    reset: dict
    actions: np.ndarray


def prepare(dataset: Path, output: Path) -> None:
    """Convert only action and scene data from the verified public dataset."""
    from pyarrow import parquet

    manifest = json.loads((dataset / "manifest.json").read_text())
    expected = {item["path"]: item["sha256"] for item in manifest["files"]}
    output.mkdir(parents=True, exist_ok=True)
    for sidecar in sorted(dataset.glob("rand_obj/*/replay_initial_values.jsonl")):
        task = sidecar.parent.name
        paths = sorted(sidecar.parent.glob("data/chunk-*/*.parquet"))
        for path in (sidecar, *paths):
            with path.open("rb") as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            if actual != expected[str(path.relative_to(dataset))]:
                raise ValueError(f"Dataset hash mismatch for {path}")
        resets = {
            int(item["episode_index"]): item["replay_initial_values"]
            for item in map(json.loads, sidecar.read_text().splitlines())
        }
        episodes, frames, actions = [], [], []
        for path in paths:
            table = parquet.read_table(
                path, columns=["episode_index", "frame_index", "action"]
            ).combine_chunks()
            column = table["action"].chunk(0)
            actions.append(column.flatten().to_numpy().reshape(len(column), column.type.list_size))
            episodes.append(table["episode_index"].to_numpy())
            frames.append(table["frame_index"].to_numpy())
        ids = np.concatenate(episodes)
        frames = np.concatenate(frames)
        actions = np.concatenate(actions)
        sequence = np.lexsort((frames, ids))
        ids, frames, actions = ids[sequence], frames[sequence], actions[sequence]
        indices, starts, counts = np.unique(ids, return_index=True, return_counts=True)
        continuous = np.array_equal(frames, np.arange(len(ids)) - np.repeat(starts, counts))
        if set(indices) != set(resets) or not continuous or not np.isfinite(actions).all():
            raise ValueError(f"Incomplete or invalid released action sequences for {task}")
        np.savez_compressed(
            output / f"{task}.npz",
            episode_ids=indices,
            offsets=np.r_[starts, len(actions)],
            actions=actions,
            initial=np.array([json.dumps(resets[int(index)], sort_keys=True) for index in indices]),
        )
        print(f"Prepared {task}: {len(indices)} released episodes", flush=True)
    (output / "provenance.json").write_text(json.dumps(manifest, indent=2) + "\n")


def demonstrations(path: Path) -> list[Demonstration]:
    with np.load(path, allow_pickle=False) as contents:
        actions = contents["actions"]
        return [
            Demonstration(int(index), json.loads(reset), actions[first:last])
            for index, reset, first, last in zip(
                contents["episode_ids"],
                contents["initial"],
                contents["offsets"][:-1],
                contents["offsets"][1:],
                strict=True,
            )
        ]


def anchors(task: str, reset: dict) -> tuple[np.ndarray, np.ndarray]:
    positions, quats = [], []
    for name, value in sorted(reset.items()):
        data = np.asarray(value, dtype=float)
        if name.startswith("orig_") and data.shape in ((3,), (7,)):
            positions.append(data[:3])
            quats.append(data[3:] if len(data) == 7 else np.array([1.0, 0.0, 0.0, 0.0]))
    if task == "click_mouse":
        from dexjoco.envs.click_mouse import MOUSEPAD_OFFSET

        positions.append(positions[0] + MOUSEPAD_OFFSET)
        quats.append(np.array([1.0, 0.0, 0.0, 0.0]))
    if not positions:
        raise ValueError(f"No reset object landmarks for {task}")
    return np.asarray(positions), np.asarray(quats)


def retarget(actions: np.ndarray, source, target, mode: str) -> np.ndarray:
    """Interpolate anchor-frame transforms by the wrist's distance to each anchor."""
    from scipy.spatial.transform import Rotation

    if mode == "fixed":
        return actions
    origin, source_quat = source
    destination, target_quat = target
    relative = (
        Rotation.from_quat(target_quat, scalar_first=True)
        * Rotation.from_quat(source_quat, scalar_first=True).inv()
    )
    angles = relative.as_rotvec()
    result = actions.copy()
    for offset in range(0, actions.shape[1], ARM_WIDTH):
        wrist = result[:, offset : offset + ARM_WIDTH]
        displacement = wrist[:, None, :3] - origin[None, :, :]
        distance_sq = np.sum(displacement**2, axis=-1)
        weights = np.exp(-(distance_sq - distance_sq.min(axis=1, keepdims=True)) / (2 * 0.12**2))
        weights /= weights.sum(axis=1, keepdims=True)
        if mode == "translation":
            wrist[:, :3] += np.einsum("ta,ai->ti", weights, destination - origin)
        else:
            mapped = np.einsum("aij,taj->tai", relative.as_matrix(), displacement) + destination
            wrist[:, :3] = np.einsum("ta,tai->ti", weights, mapped)
            blended = Rotation.from_rotvec(np.einsum("ta,ai->ti", weights, angles))
            wrist[:, 3:7] = (blended * Rotation.from_quat(wrist[:, 3:7], scalar_first=True)).as_quat(
                scalar_first=True
            )
    if not np.isfinite(result).all():
        raise ValueError("Geometry alignment produced a nonfinite wrist command")
    return result


def roll(env, actions: np.ndarray) -> dict:
    elapsed = []
    warnings = env.data.warning.number.sum()
    success = False
    for tick in range(min(env._max_episode_steps, len(actions) + 60)):
        start = perf_counter_ns()
        _, _, terminated, truncated, info = env.step(actions[min(tick, len(actions) - 1)])
        elapsed.append((perf_counter_ns() - start) / 1000.0)
        success = bool(info["is_success"])
        if success or terminated or truncated:
            break
    return {
        "success": success,
        "ticks": len(elapsed),
        "step_p99_us": float(np.percentile(elapsed, 99)),
        "warnings": int(env.data.warning.number.sum() - warnings),
        "finite": bool(np.isfinite(env.data.qpos).all()),
    }


def run(
    root: Path, inputs: Path, output: Path, tasks: tuple[str, ...], replay_count: int, seeds: tuple[int, ...]
) -> dict:
    import gymnasium as gym
    import mujoco

    sys.path.insert(0, str(root / "dexjoco1" / "src"))
    provenance = root.parent / "revision.json"
    source_data = inputs / "provenance.json"
    report = {
        "scope": "native v1.1 task success on seeded resets using simulator object and target landmarks",
        "upstream_revision": json.loads(provenance.read_text()) if provenance.is_file() else None,
        "dataset": json.loads(source_data.read_text()).get("revision") if source_data.is_file() else None,
        "mujoco": mujoco.__version__,
        "test_seeds": seeds,
        "tasks": {},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    for task in tasks:
        module = importlib.import_module(f"dexjoco.envs.{task}")
        factory = next(
            obj
            for obj in vars(module).values()
            if isinstance(obj, type) and issubclass(obj, gym.Env) and getattr(obj, "task", None) == task
        )
        env = factory(render_mode="none")
        try:
            data = demonstrations(inputs / f"{task}.npz")
            evidence, replay, rows = [], [], []
            sample_ids = set(np.linspace(0, len(data) - 1, replay_count, dtype=int).tolist())
            for sample in data:
                if sample.index in sample_ids:
                    env.reset(seed=sample.index, options={"initial_state": sample.reset})
                    replay.append({"episode": sample.index, **roll(env, sample.actions)})
                if sample.index % 5 != 4:
                    evidence.append((sample, anchors(task, sample.reset)))
            for seed in seeds:
                methods = np.roll(METHODS, seed % len(METHODS))
                for mode in methods:
                    _, info = env.reset(seed=seed)
                    before = perf_counter_ns()
                    target = anchors(task, info["initial_state"])
                    sample, source = min(
                        evidence, key=lambda entry: float(np.mean((entry[1][0] - target[0]) ** 2))
                    )
                    actions = retarget(sample.actions, source, target, str(mode))
                    prepare_ms = (perf_counter_ns() - before) / 1e6
                    rows.append(
                        {
                            "seed": seed,
                            "mode": str(mode),
                            "episode": sample.index,
                            "prepare_ms": prepare_ms,
                            **roll(env, actions),
                        }
                    )
            groups = {}
            for mode in METHODS:
                selected = [row for row in rows if row["mode"] == mode]
                groups[mode] = {
                    "n": len(selected),
                    "success": sum(
                        row["success"] and row["finite"] and not row["warnings"] for row in selected
                    ),
                    "prepare_ms_median": median(row["prepare_ms"] for row in selected),
                    "warnings": sum(row["warnings"] for row in selected),
                }
            report["tasks"][task] = {"groups": groups, "native_demo_replays": replay, "trials": rows}
            staging = output.with_suffix(".tmp")
            staging.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            staging.replace(output)
            print(
                f"DexJoCo {task}: " + ", ".join(f"{mode} {groups[mode]['success']}" for mode in METHODS),
                flush=True,
            )
        finally:
            env.close()
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("dataset", type=Path)
    prep.add_argument("output", type=Path)
    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("root", type=Path)
    evaluate.add_argument("inputs", type=Path)
    evaluate.add_argument("output", type=Path)
    evaluate.add_argument("--tasks", nargs="+")
    evaluate.add_argument("--replays", type=int, default=12)
    evaluate.add_argument("--seeds", type=int, nargs="+", default=list(TEST_SEEDS))
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.dataset, args.output)
    else:
        tasks = args.tasks or sorted(path.stem for path in args.inputs.glob("*.npz"))
        if not tasks or args.replays < 0 or len(set(args.seeds)) != len(args.seeds):
            parser.error("Provide task data, unique test seeds, and a nonnegative demo replay count")
        run(args.root.resolve(), args.inputs, args.output, tuple(tasks), args.replays, tuple(args.seeds))
