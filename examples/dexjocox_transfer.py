"""Transfer DexJoCo v1.1 motions to the native seven-hand DexJoCo-X evaluator."""

import argparse
import gc
import json
import os
import sys
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np
from dexjoco_transfer import anchors, demonstrations, retarget
from dexjocox_portability import controller_math
from scipy.spatial.transform import Rotation

TASKS = ("hammer_nail", "pick_bucket")
MODES = ("fixed", "aligned")


def _reset_geometry(runtime) -> dict:
    data = runtime.d
    if runtime.task == "pick_bucket":
        return {
            "orig_bucket_pose": data.jnt("bucket_root").qpos.copy(),
            "orig_boxed_food_pose": data.jnt("boxed_food_0_freejoint").qpos.copy(),
        }
    return {
        "orig_hammer_pose": data.jnt("hammer_joint").qpos.copy(),
        "orig_nail_pose": np.r_[runtime.e._nail_init_pos, runtime.e._nail_init_quat],
    }


def _closed_loop(runtime, actions: np.ndarray, source_codec, *, tail: int = 60) -> dict:
    """Track the older absolute wrist path through the released current-TCP delta contract."""
    desired = Rotation.from_quat(actions[:, 3:7], scalar_first=True)
    roles = source_codec.action(actions[:, 7:])
    codec = runtime.codecs["right"]
    common = source_codec.mask & codec.mask
    home = codec.action(runtime.e.hold_action()["right"][6:])
    goal = np.zeros(80)
    phase = 0.0
    end = 0
    clipped = 0
    elapsed = []
    success = False
    for tick in range(runtime.e.contract["max_episode_steps"]):
        started = perf_counter_ns()
        state = runtime.observation()["state"]
        frame = min(int(phase), len(actions) - 1)
        tcp_delta = actions[frame, :3] - state[:3]
        rot_delta = (desired[frame] * Rotation.from_rotvec(state[3:6]).inv()).as_rotvec()
        goal[:6] = np.r_[tcp_delta, rot_delta]
        goal[6:38] = home
        goal[6:38][common] = roles[frame, common]
        success, terminated, truncated, count, _ = runtime.step(goal)
        elapsed.append((perf_counter_ns() - started) / 1000)
        clipped += count
        # The old source runs at 50 Hz. Slow its clock while the native 20 Hz wrist catches up.
        lag = max(
            1.0,
            np.max(abs(tcp_delta)) / runtime.e._translation_bound,
            np.max(abs(rot_delta)) / runtime.e._rotation_bound,
        )
        phase += 2.5 / lag
        end = end + 1 if frame == len(actions) - 1 else 0
        if success or terminated or truncated or end >= tail:
            break
    return {
        "success": success,
        "ticks": tick + 1,
        "clipped_action_components": clipped,
        "tick_p99_us": float(np.percentile(elapsed, 99)),
        "warnings": int(runtime.d.warning.number.sum()),
    }


def run(
    root: Path, input_dir: Path, output: Path, tasks: tuple[str, ...], hands: tuple[str, ...], count: int
) -> dict:
    os.environ.setdefault("MUJOCO_GL", "disable")
    if sys.platform == "darwin":
        os.environ.setdefault("PYOPENGL_PLATFORM", "darwin")
    sys.path[:0] = [str(root / "evaluation"), str(root / "simulator")]
    with controller_math():
        from runtime import PROTOCOL, Runtime, codec_for

    source_codec = codec_for("allegro", "faas", "right")
    revision = root.parent / "revision.json"
    data_manifest = input_dir / "provenance.json"
    report = {
        "scope": "direct-step diagnostic on official DexJoCo-X scene seeds using privileged reset landmarks",
        "protocol": PROTOCOL["version"],
        "upstream_revision": json.loads(revision.read_text()) if revision.is_file() else None,
        "source_data_revision": json.loads(data_manifest.read_text()).get("revision")
        if data_manifest.is_file()
        else None,
        "source": "DexJoCo v1.1 rand_obj, demonstration IDs excluding 4 modulo 5",
        "morphology_adapter": "release FAAS common slots with target home values in other slots",
        "official_episode_count_per_cell": PROTOCOL["episodes_per_hand_task_pair"],
        "diagnostic_episodes_per_mode": count,
        "cells": [],
    }
    if count < 1 or count > PROTOCOL["episodes_per_hand_task_pair"] or set(hands) - set(PROTOCOL["hands"]):
        raise ValueError("Select released hands and a positive number of available scene seeds")
    output.parent.mkdir(parents=True, exist_ok=True)
    for task in tasks:
        catalog = [
            (sample, anchors(task, sample.reset))
            for sample in demonstrations(input_dir / f"{task}.npz")
            if sample.index % 5 != 4
        ]
        seeds = PROTOCOL["test_scene_seeds"][task][:count]
        for hand in hands:
            runtime = Runtime(task, hand, seeds[0], "arm40_v1", "faas", render=False)
            result = []
            try:
                for seed in seeds:
                    for mode in np.roll(MODES, seed % 2):
                        runtime.e.reset(seed=seed)
                        target = anchors(task, _reset_geometry(runtime))
                        sample, source = min(
                            catalog, key=lambda row: float(np.mean((row[1][0] - target[0]) ** 2))
                        )
                        actions = retarget(
                            sample.actions, source, target, "translation" if mode == "aligned" else "fixed"
                        )
                        result.append(
                            {
                                "seed": seed,
                                "mode": str(mode),
                                "source_episode": sample.index,
                                **_closed_loop(runtime, actions, source_codec),
                            }
                        )
                groups = {}
                for mode in MODES:
                    rows = [trial for trial in result if trial["mode"] == mode]
                    groups[mode] = {
                        "n": len(rows),
                        "success": sum(row["success"] and not row["warnings"] for row in rows),
                        "median_tick_p99_us": median(row["tick_p99_us"] for row in rows),
                        "warnings": sum(row["warnings"] for row in rows),
                    }
                report["cells"].append(
                    {
                        "task": task,
                        "hand": hand,
                        "model_binding": runtime.model_binding,
                        "seeds": seeds,
                        "groups": groups,
                        "trials": result,
                    }
                )
                temporary = output.with_suffix(".tmp")
                temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
                temporary.replace(output)
                print(
                    f"DexJoCo-X {task}/{hand}: fixed {groups['fixed']['success']}, aligned {groups['aligned']['success']}",
                    flush=True,
                )
            finally:
                runtime.close()
                del runtime
                gc.collect()
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    parser.add_argument(
        "--hands",
        nargs="+",
        default=("allegro", "inspire", "leap", "linkerhand_l20", "sharpa_wave", "wuji", "xhand"),
    )
    parser.add_argument("--episodes", type=int, default=5)
    args = parser.parse_args()
    run(args.root.resolve(), args.inputs, args.output, tuple(args.tasks), tuple(args.hands), args.episodes)
