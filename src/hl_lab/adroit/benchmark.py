"""Fit on designated seeds and measure closed-loop transfer through Gymnasium."""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np

from .demos import load, success_metrics
from .model import TASKS, make, verify_assets
from .policy import MODES, Controller, Experience, Recipe
from .validate import require_commissioning, write_report

CALIBRATION_SEEDS = tuple(range(5101, 5107))
TEST_SEEDS = tuple(range(6101, 6121))
RECIPE_CHOICES = (Recipe(4, 0.0, 1.6), Recipe(8, 0.18, 0.8), Recipe(4, 0.34, 0.3), Recipe(2, 0.0, 3.0))


def _memory(task: str, data: Path) -> tuple[dict, Experience]:
    metadata, episodes = load(task, data)
    training = [episode for episode in episodes if episode.episode % 5 != 4]
    return metadata, Experience(task, training)


def rollout(env, memory: Experience, mode: str, recipe: Recipe, seed: int) -> dict:
    observation, _ = env.reset(seed=seed)
    base = env.unwrapped
    controller = Controller(memory, mode, recipe, base.act_rng)
    ticks = env.spec.max_episode_steps
    success, rewards, latency = [], [], []
    for tick in range(ticks):
        before = perf_counter_ns()
        action = controller.act(observation, tick)
        acted = perf_counter_ns()
        observation, reward, terminated, truncated, info = env.step(action)
        stepped = perf_counter_ns()
        success.append(info["success"])
        rewards.append(reward)
        latency.append(((acted - before) / 1000.0, (stepped - acted) / 1000.0, (stepped - before) / 1000.0))
        if terminated or truncated:
            break
    if not np.isfinite(observation).all() or not np.isfinite(rewards).all():
        raise RuntimeError(f"Nonfinite state while running {memory.task} seed {seed}")
    control, physics, tick_time = np.percentile(latency, 99, axis=0).tolist()
    return {
        "task": memory.task,
        "environment": env.spec.id,
        "mode": mode,
        "seed": seed,
        "steps": len(success),
        **success_metrics(np.array(success, dtype=bool)),
        "return": float(sum(rewards)),
        "phase_switches": controller.switches,
        "warnings": int(base.data.warning.number.sum()),
        "controller_p99_us": control,
        "step_p99_us": physics,
        "tick_p99_us": tick_time,
        "tick_overruns": sum(row[2] > base.dt * 1e6 for row in latency),
    }


def fit(tasks: tuple[str, ...], data: Path, audit: Path, output: Path) -> dict:
    require_commissioning(audit)
    results = {}
    for task in tasks:
        source, memory = _memory(task, data)
        profiles = {}
        with make(task) as env:
            for mode in MODES:
                candidates = RECIPE_CHOICES if mode in ("feedback", "phase") else (Recipe(),)
                evaluated = [
                    [rollout(env, memory, mode, recipe, seed) for seed in CALIBRATION_SEEDS]
                    for recipe in candidates
                ]
                index = max(
                    range(len(candidates)),
                    key=lambda key: (
                        sum(row["successful_ticks"] >= 20 and not row["warnings"] for row in evaluated[key]),
                        sum(row["successful_ticks"] for row in evaluated[key]),
                        median(row["return"] for row in evaluated[key]),
                    ),
                )
                profiles[mode] = {
                    "recipe": asdict(candidates[index]),
                    "candidates": [
                        {"recipe": asdict(recipe), "trials": rows}
                        for recipe, rows in zip(candidates, evaluated, strict=True)
                    ],
                }
                print(
                    f"{task} {mode}: calibration success ticks {sum(row['successful_ticks'] for row in evaluated[index])}",
                    flush=True,
                )
        results[task] = {
            "source": source["source"],
            "sha256": source["sha256"],
            "training_episode_ids": [episode.episode for episode in memory.episodes],
            "controllers": profiles,
        }
    release = {
        "schema": 1,
        "commissioning_sha256": hashlib.sha256(audit.read_bytes()).hexdigest(),
        "calibration_seeds": CALIBRATION_SEEDS,
        "tasks": results,
    }
    write_report(output, release)
    return release


def benchmark(
    tasks: tuple[str, ...], data: Path, audit: Path, release: Path, seeds: tuple[int, ...], output: Path
) -> dict:
    require_commissioning(audit)
    if set(seeds) & set(CALIBRATION_SEEDS):
        raise ValueError("Benchmark seeds must be disjoint from calibration seeds")
    recipes = json.loads(release.read_text())
    if (
        recipes.get("schema") != 1
        or recipes.get("commissioning_sha256") != hashlib.sha256(audit.read_bytes()).hexdigest()
    ):
        raise ValueError("The controller release must match its ADROIT commissioning report")
    rows = []
    groups = []
    for task in tasks:
        metadata, memory = _memory(task, data)
        configs = recipes["tasks"][task]
        if configs["sha256"] != metadata["sha256"]:
            raise ValueError(f"The demonstration file for {task} changed after calibration")
        with make(task) as env:
            if not verify_assets(task, Path(env.unwrapped.fullpath))["passed"]:
                raise ValueError(f"The installed assets for {TASKS[task].env_id} changed")
            for seed in seeds:
                offset = seed % len(MODES)
                for mode in MODES[offset:] + MODES[:offset]:
                    rows.append(
                        rollout(env, memory, mode, Recipe(**configs["controllers"][mode]["recipe"]), seed)
                    )
        for mode in MODES:
            paired = [row for row in rows if row["task"] == task and row["mode"] == mode]
            groups.append(
                {
                    "task": task,
                    "mode": mode,
                    "n": len(paired),
                    "ever_reached_goal": sum(row["ever"] for row in paired),
                    "last_tick_success": sum(row["last"] for row in paired),
                    "at_least_20_successful_ticks": sum(row["successful_ticks"] >= 20 for row in paired),
                    "median_return": median(row["return"] for row in paired),
                    "median_controller_p99_us": median(row["controller_p99_us"] for row in paired),
                    "median_tick_p99_us": median(row["tick_p99_us"] for row in paired),
                    "total_overruns": sum(row["tick_overruns"] for row in paired),
                }
            )
        print(f"Finished {task} on {len(seeds)} held-out reset seeds", flush=True)
    result = {
        "schema": 1,
        "release": str(release),
        "commissioning_report": str(audit),
        "test_seeds": seeds,
        "groups": groups,
        "trials": rows,
    }
    write_report(output, result)
    return result
