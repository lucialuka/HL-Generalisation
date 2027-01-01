"""Align Relocate demonstration motions to the new object and goal geometry."""

from collections.abc import Mapping
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import mujoco
import numpy as np

from .benchmark import CALIBRATION_SEEDS, TEST_SEEDS
from .demos import Demonstration, load
from .model import make
from .planning import (
    Candidate,
    catalog,
    execute_candidate,
    execute_plan,
    predict,
    select_plan,
)
from .validate import require_commissioning, write_report

SLIDES = ("ARTx", "ARTy", "ARTz")


def retarget(
    env, candidates: list[Candidate], demonstrations: Mapping[int, Demonstration]
) -> list[Candidate]:
    base = env.unwrapped
    model, data = base.model, base.data
    state = base.get_env_state()
    drives = [model.actuator(f"A_{name}").id for name in SLIDES]
    joints = model.actuator_trnid[drives, 0]
    dofs = model.jnt_dofadr[joints]
    jacobian = np.empty((3, model.nv))
    mujoco.mj_jacSite(model, data, jacobian, None, base.S_grasp_site_id)
    joint_to_command = -model.actuator_biasprm[drives, 1] / model.actuator_gainprm[drives, 0]
    world_to_command = np.diag(joint_to_command / base.act_rng[drives]) @ np.linalg.inv(jacobian[:, dofs])
    aligned = []
    for candidate in candidates:
        episode = demonstrations[candidate.episode]
        ticks = np.minimum(
            (np.arange(len(candidate.actions)) * candidate.speed).astype(int), len(episode.actions) - 1
        )
        origin = episode.initial["obj_pos"]
        goal = episode.initial["target_pos"]
        object_positions = goal + episode.observations[ticks, 36:39]
        transport = goal - origin
        progress = (object_positions - origin) @ transport / (transport @ transport)
        fraction = np.clip((progress - 0.24) / 0.59, 0.0, 1.0)[:, None]
        approach = state["obj_pos"] - origin
        delivery = state["target_pos"] - goal
        translation = (1 - fraction) * approach + fraction * delivery
        command = candidate.actions.copy()
        command[:, drives] = np.clip(command[:, drives] + translation @ world_to_command.T, -1, 1)
        aligned.append(Candidate(candidate.episode, candidate.speed, command))
    return aligned


def fit_templates(twin, library, demonstrations) -> dict:
    templates = {}
    for mode in ("plain", "aligned"):
        scores = np.zeros((len(library), 3))
        for seed in CALIBRATION_SEEDS:
            twin.reset(seed=seed)
            options = retarget(twin, library, demonstrations) if mode == "aligned" else library
            for index, candidate in enumerate(options):
                result = predict(twin, candidate, seed)
                if result is not None:
                    scores[index] += (result.ticks_at_goal >= 20, result.ticks_at_goal, result.reward)
                else:
                    scores[index, 2] -= 1e6
        index = max(range(len(scores)), key=lambda item: tuple(scores[item]))
        templates[mode] = library[index], scores[index].tolist()
        print(f"Calibrated the {mode} template on {len(CALIBRATION_SEEDS)} resets", flush=True)
    return templates


def experiment(data: Path, audit: Path, seeds: tuple[int, ...], output: Path, *, single=False) -> dict:
    require_commissioning(audit)
    if set(seeds) & (set(CALIBRATION_SEEDS) | set(TEST_SEEDS)):
        raise ValueError("Use a fresh seed cohort for the Relocate alignment comparison")
    metadata, episodes = load("relocate", data)
    demonstrations = {episode.episode: episode for episode in episodes}
    runs = []
    with make("relocate") as env, make("relocate") as twin:
        library = catalog(episodes, env.spec.max_episode_steps)
        templates = fit_templates(twin, library, demonstrations) if single else None
        for seed in seeds:
            rows = []
            order = ("plain", "aligned") if seed % 2 else ("aligned", "plain")
            for mode in order:
                if templates is not None:
                    observation, _ = env.reset(seed=seed)
                    before = perf_counter_ns()
                    template, _ = templates[mode]
                    candidate = (
                        retarget(env, [template], demonstrations)[0] if mode == "aligned" else template
                    )
                    startup_ms = (perf_counter_ns() - before) / 1e6
                    trial = execute_candidate(env, candidate, observation, seed)
                else:
                    before = perf_counter_ns()
                    twin.reset(seed=seed)
                    candidates = retarget(twin, library, demonstrations) if mode == "aligned" else library
                    prediction = select_plan(twin, candidates, seed)
                    startup_ms = (perf_counter_ns() - before) / 1e6
                    trial = execute_plan(env, prediction, seed)
                rows.append({"mode": mode, "startup_ms": startup_ms, **trial})
            runs.extend(rows)
            print(
                f"Relocate {seed} " + ", ".join(f"{row['mode']} {row['successful_ticks']}" for row in rows),
                flush=True,
            )
    summaries = {}
    for mode in ("plain", "aligned"):
        trials = [row for row in runs if row["mode"] == mode]
        summaries[mode] = {
            "n": len(trials),
            "at_least_20_goal_ticks": sum(row["successful_ticks"] >= 20 for row in trials),
            "median_startup_ms": median(row["startup_ms"] for row in trials),
            "median_execution_p99_us": median(row["execution_p99_us"] for row in trials),
            "execution_overruns": sum(row["execution_overruns"] for row in trials),
        }
    summary = {
        "scope": "paired Relocate comparison under the native 200-tick horizon",
        "dataset": metadata["source"],
        "dataset_sha256": metadata["sha256"],
        "simulated_candidates_per_test_reset": 0 if single else len(library),
        "template_calibration_seeds": CALIBRATION_SEEDS if single else (),
        "templates": {
            mode: {
                "episode": candidate.episode,
                "speed": candidate.speed,
                "calibration_qualifying_resets": int(score[0]),
                "calibration_goal_ticks": int(score[1]),
            }
            for mode, (candidate, score) in templates.items()
        }
        if templates is not None
        else None,
        "test_seeds": seeds,
        "groups": summaries,
        "trials": runs,
    }
    write_report(output, summary)
    return summary
