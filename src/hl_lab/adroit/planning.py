"""Select from time-scaled human commands using the commissioned dynamics."""

from dataclasses import dataclass
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np

from .benchmark import CALIBRATION_SEEDS
from .demos import Demonstration, load, success_metrics
from .model import TASKS, make
from .validate import require_commissioning, write_report

SPEEDS = (1.0, 1.35, 1.7, 2.2)


@dataclass(frozen=True)
class Candidate:
    episode: int
    speed: float
    actions: np.ndarray


@dataclass(frozen=True)
class Prediction:
    candidate: Candidate
    ticks_at_goal: int
    reward: float
    observation: np.ndarray


def catalog(episodes: list[Demonstration], horizon: int) -> list[Candidate]:
    return [
        Candidate(
            episode.episode,
            speed,
            episode.actions[
                np.minimum(
                    (np.arange(horizon) * speed).astype(int), len(episode.actions) - 1
                )
            ],
        )
        for episode in episodes
        if episode.episode % 5 != 4
        for speed in SPEEDS
    ]


def predict(twin, candidate: Candidate, seed: int) -> Prediction | None:
    observation, _ = twin.reset(seed=seed)
    states = [observation]
    ticks_at_goal = 0
    reward = 0.0
    for action in candidate.actions:
        observation, value, terminated, truncated, info = twin.step(action)
        states.append(observation)
        ticks_at_goal += int(info["success"])
        reward += value
        if terminated or truncated:
            break
    if (
        twin.unwrapped.data.warning.number.sum()
        or not np.isfinite(states).all()
        or not np.isfinite(reward)
    ):
        return None
    return Prediction(candidate, ticks_at_goal, float(reward), np.asarray(states))


def select_plan(
    twin, candidates: list[Candidate], seed: int, progress=None
) -> Prediction:
    best = None
    for index, candidate in enumerate(candidates, start=1):
        result = predict(twin, candidate, seed)
        if result is not None and (
            best is None
            or (result.ticks_at_goal, result.reward) > (best.ticks_at_goal, best.reward)
        ):
            best = result
        if progress is not None:
            progress(index, len(candidates), best.ticks_at_goal if best else 0)
    if best is None:
        raise RuntimeError(
            "Every catalog candidate failed to produce a finite simulation"
        )
    return best


def compress(
    twin, candidates: list[Candidate], budget: int
) -> tuple[list[Candidate], list[list[int]]]:
    """Greedily retain commands that cover distinct calibration reset conditions."""
    scores = np.zeros((len(candidates), len(CALIBRATION_SEEDS)))
    successes = np.zeros_like(scores, dtype=int)
    for col, seed in enumerate(CALIBRATION_SEEDS):
        outcomes = [predict(twin, candidate, seed) for candidate in candidates]
        rewards = np.array(
            [result.reward if result else -np.inf for result in outcomes]
        )
        rank = np.argsort(np.argsort(rewards, kind="stable"), kind="stable") / len(
            candidates
        )
        hits = [result.ticks_at_goal if result else 0 for result in outcomes]
        successes[:, col] = hits
        scores[:, col] = (
            2.0 * (successes[:, col] >= 20)
            + successes[:, col] / len(candidates[0].actions)
            + 0.05 * rank
        )
        scores[~np.isfinite(rewards), col] = -1
    selected = []
    coverage = np.zeros(len(CALIBRATION_SEEDS))
    for _ in range(min(budget, len(candidates))):
        gains = np.maximum(scores - coverage, 0).sum(axis=1)
        gains[selected] = -1
        index = int(np.argmax(gains))
        selected.append(index)
        coverage = np.maximum(coverage, scores[index])
    return [candidates[index] for index in selected], successes[selected].tolist()


def execute_plan(env, prediction: Prediction, seed: int) -> dict:
    observation, _ = env.reset(seed=seed)
    return execute_candidate(env, prediction.candidate, observation, seed, prediction)


def execute_candidate(
    env,
    candidate: Candidate,
    observation: np.ndarray,
    seed: int,
    prediction=None,
    *,
    observer=None,
) -> dict:
    delta = (
        None
        if prediction is None
        else float(np.max(abs(prediction.observation[0] - observation)))
    )
    times, success = [], []
    reward = 0.0
    for tick, action in enumerate(candidate.actions):
        before = perf_counter_ns()
        observation, value, terminated, truncated, info = env.step(action)
        times.append((perf_counter_ns() - before) / 1000.0)
        success.append(info["success"])
        reward += value
        if prediction is not None:
            delta = max(
                delta,
                float(np.max(abs(prediction.observation[tick + 1] - observation))),
            )
        if observer is not None:
            observer(env.unwrapped, tick + 1, bool(info["success"]))
        if terminated or truncated:
            break
    if not np.isfinite(observation).all() or not np.isfinite(reward):
        raise RuntimeError(f"Nonfinite result while executing seed {seed}")
    return {
        "seed": seed,
        "source_episode": candidate.episode,
        "speed": candidate.speed,
        "ticks": len(success),
        "predicted_successful_ticks": None
        if prediction is None
        else prediction.ticks_at_goal,
        **success_metrics(np.asarray(success, dtype=bool)),
        "return": reward,
        "max_prediction_observation_delta": delta,
        "execution_p99_us": float(np.percentile(times, 99)),
        "execution_overruns": sum(
            elapsed > env.unwrapped.dt * 1e6 for elapsed in times
        ),
        "warnings": int(env.unwrapped.data.warning.number.sum()),
    }


def benchmark_catalog(
    tasks: tuple[str, ...],
    data: Path,
    audit: Path,
    seeds: tuple[int, ...],
    output: Path,
    budget: int | None = None,
) -> dict:
    require_commissioning(audit)
    if set(seeds) & set(CALIBRATION_SEEDS):
        raise ValueError("Catalog test seeds must be disjoint from calibration seeds")
    report = {
        "scope": "one execution per reset, exact same-model predictions before the first control tick",
        "commissioning_report": str(audit),
        "tested_time_scales": SPEEDS,
        "seeds": seeds,
        "tasks": {},
    }
    for task in tasks:
        source, episodes = load(task, data)
        trials = []
        compression = None
        with make(task) as env, make(task) as twin:
            candidates = catalog(episodes, env.spec.max_episode_steps)
            if budget is not None:
                before = perf_counter_ns()
                candidates, coverage = compress(twin, candidates, budget)
                compression = {
                    "seeds": CALIBRATION_SEEDS,
                    "requested_budget": budget,
                    "seconds": (perf_counter_ns() - before) / 1e9,
                    "retained": [
                        {
                            "episode": item.episode,
                            "speed": item.speed,
                            "goal_ticks": hits,
                        }
                        for item, hits in zip(candidates, coverage, strict=True)
                    ],
                }
            for seed in seeds:
                before = perf_counter_ns()
                prediction = select_plan(twin, candidates, seed)
                planning_ms = (perf_counter_ns() - before) / 1e6
                trial = execute_plan(env, prediction, seed)
                trials.append({**trial, "planning_ms": planning_ms})
                print(
                    f"{task} {seed}: {trial['successful_ticks']} goal ticks, {planning_ms:.0f} ms planning",
                    flush=True,
                )
        report["tasks"][task] = {
            "environment": TASKS[task].env_id,
            "dataset": source["source"],
            "dataset_sha256": source["sha256"],
            "candidate_count": len(candidates),
            "compression": compression,
            "n": len(trials),
            "at_least_20_successful_ticks": sum(
                trial["successful_ticks"] >= 20 for trial in trials
            ),
            "ever_reached_goal": sum(trial["ever"] for trial in trials),
            "median_planning_ms": median(trial["planning_ms"] for trial in trials),
            "median_execution_p99_us": median(
                trial["execution_p99_us"] for trial in trials
            ),
            "max_prediction_observation_delta": max(
                trial["max_prediction_observation_delta"] for trial in trials
            ),
            "execution_overruns": sum(trial["execution_overruns"] for trial in trials),
            "trials": trials,
        }
        write_report(output, report)
    return report
