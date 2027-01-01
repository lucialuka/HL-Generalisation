"""Run native camera-free integration checks in the release's Python environment."""

import argparse
import importlib
import json
import sys
from pathlib import Path

import mujoco
import numpy as np


def dexjoco(root: Path, seed: int) -> list[dict]:
    import gymnasium as gym

    source = root / "dexjoco1" / "src"
    sys.path.insert(0, str(source))
    envs = source / "dexjoco" / "envs"
    tasks = sorted(file.stem for file in envs.glob("*.py") if file.stem != "__init__")
    if len(tasks) != 11:
        raise ValueError(f"Expected eleven released DexJoCo tasks under {envs}")
    rows = []
    for task in tasks:
        module = importlib.import_module(f"dexjoco.envs.{task}")
        factory = next(
            obj
            for obj in vars(module).values()
            if isinstance(obj, type) and issubclass(obj, gym.Env) and getattr(obj, "task", None) == task
        )
        env = factory(render_mode="none")
        try:
            observation, _ = env.reset(seed=seed)
            action = np.clip(observation["agent_pos"], env.action_space.low, env.action_space.high)
            action = action.astype(env.action_space.dtype)
            if not env.action_space.contains(action):
                raise RuntimeError(f"Reset pose does not fit the native action space for {task}")
            for tick in range(64):
                observation, _, terminated, truncated, info = env.step(action)
                if terminated or truncated:
                    break
            row = {
                "task": task,
                "seed": seed,
                "ticks": tick + 1,
                "actuators": env.model.nu,
                "action_dims": action.size,
                "physics_timestep_s": env.model.opt.timestep,
                "goal_reached": bool(info["is_success"]),
                "warnings": int(env.data.warning.number.sum()),
                "finite": bool(
                    np.isfinite(env.data.qpos).all() and np.isfinite(observation["agent_pos"]).all()
                ),
            }
            rows.append(row)
            print(row, flush=True)
        finally:
            env.close()
    return rows


def bidex(root: Path, seed: int) -> list[dict]:
    sys.path.insert(0, str(root))
    from bidex import BiDexEnv, load_task

    task = load_task("Memory", "uncover_red_cube")
    env = BiDexEnv(task, control_mode="joint", cameras=[])
    try:
        observation = env.reset(seed=seed)
        keys = ("arm_joint_position", "dex_joint_position")
        action = {key: observation[key].copy() for key in keys}
        for tick in range(64):
            observation, reward, terminated, info = env.step(action)
            if terminated:
                break
        row = {
            "task": "Memory/uncover_red_cube",
            "seed": seed,
            "ticks": tick + 1,
            "reward": float(reward),
            "terminated": bool(terminated),
            "score": float(info["score"]) if info.get("score") is not None else None,
            "action_dims": sum(action[key].size for key in keys),
            "finite": bool(all(np.isfinite(observation[key]).all() for key in keys)),
        }
        print(row, flush=True)
        return [row]
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=("dexjoco", "bidex"))
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    upstream = args.root.resolve()
    run = dexjoco if args.suite == "dexjoco" else bidex
    rows = run(upstream, args.seed)
    provenance = upstream.parent / "revision.json"
    report = {
        "scope": "native camera-free reset-pose hold",
        "suite": args.suite,
        "engine": mujoco.__version__,
        "revision": json.loads(provenance.read_text()) if provenance.is_file() else None,
        "passed": all(row["finite"] and row.get("warnings", 0) == 0 for row in rows),
        "tasks": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if not report["passed"]:
        raise SystemExit(1)
