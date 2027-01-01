"""Fit stage-specific timing and evaluate tool use on native Hammer resets."""

import hashlib
import json
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import mujoco
import numpy as np
from mujoco.rollout import Rollout

from .benchmark import CALIBRATION_SEEDS, TEST_SEEDS
from .demos import load
from .model import make
from .planning import Candidate, execute_candidate
from .validate import require_commissioning, write_report

HAMMER_SEEDS = tuple(range(6701, 6721))
TIMING_GRID = ((0.38, 0.50, 0.63, 0.80, 1.0), (0.58, 0.82, 1.05), (0.55, 0.80, 1.10))
ALIGNMENT_GRID = (0.0, 0.65, 1.0)
MIN_TICKS = (28, 14, 12)
MODES = ("uniform-nearest", "phase-nearest", "phase-search")


@dataclass(frozen=True)
class SourceMotion:
    episode: int
    actions: np.ndarray
    knots: tuple[int, int, int]
    board_height: float
    height_jacobian: np.ndarray


@dataclass(frozen=True)
class Timing:
    episode: int
    lengths: tuple[int, int, int]
    alignment: float


def source_motions(base, episodes) -> dict[int, SourceMotion]:
    """Locate lift, nail advance, and terminal strike in training replays."""
    phases = {}
    model = base.model
    nail_address = int(model.joint("nail_dir").qposadr[0])
    arm = [model.actuator(f"A_{name}").id for name in ("ARRx", "ARRy", "WRJ1", "WRJ0")]
    dofs = model.jnt_dofadr[model.actuator_trnid[arm, 0]]
    command_per_rad = -model.actuator_biasprm[arm, 1] / (
        model.actuator_gainprm[arm, 0] * base.act_rng[arm]
    )
    palm = model.site_bodyid[base.S_grasp_site_id]
    kinematics = mujoco.MjData(model)
    for episode in episodes:
        if episode.episode % 5 == 4:
            continue
        base.reset(seed=episode.seed, options={"initial_state_dict": episode.initial})
        lift, nail, head, hand = [], [], [], []
        for action in episode.actions:
            base.step(action)
            data = base.data
            tool = data.site_xpos[base.tool_site_id]
            lift.append(min(data.xpos[base.obj_body_id, 2], tool[2]))
            nail.append(data.qpos[nail_address])
            head.append(tool.copy())
            hand.append(data.qpos[: model.nu].copy())
        nail = np.asarray(nail)
        reach = np.flatnonzero(np.asarray(lift) > 0.075)
        strike = np.flatnonzero(nail > 0.02)
        if not len(reach) or not len(strike):
            continue
        first = int(reach[0])
        second = max(int(strike[0]), first + 12)
        completed = np.flatnonzero(nail >= 0.081)
        terminal = int(completed[0]) if len(completed) else int(np.argmax(nail))
        third = min(len(nail) - 1, max(terminal, second + 20) + 8)
        if second >= third:
            continue
        kinematics.qpos[: model.nu] = hand[second]
        mujoco.mj_forward(model, kinematics)
        jacobian = np.empty((3, model.nv))
        mujoco.mj_jac(model, kinematics, jacobian, None, head[second], palm)
        arm_jacobian = jacobian[:, dofs]
        inverse = arm_jacobian.T @ np.linalg.solve(
            arm_jacobian @ arm_jacobian.T + 0.012**2 * np.eye(3), [0.0, 0.0, 1.0]
        )
        height_jacobian = np.zeros(model.nu)
        height_jacobian[arm] = command_per_rad * inverse
        phases[episode.episode] = SourceMotion(
            episode.episode,
            episode.actions,
            (first, second, third),
            float(episode.initial["board_pos"][2]),
            height_jacobian,
        )
    if not phases:
        raise ValueError(
            "No Hammer demonstration contains both a lift and nail advance"
        )
    return phases


def motion_bank(sources: dict[int, SourceMotion]) -> list[Timing]:
    timings = []
    for source in sources.values():
        spans = np.diff((0, *source.knots))
        for speeds, alignment in product(product(*TIMING_GRID), ALIGNMENT_GRID):
            lengths = tuple(
                max(minimum, round(float(span) * rate))
                for span, rate, minimum in zip(spans, speeds, MIN_TICKS, strict=True)
            )
            timings.append(Timing(source.episode, lengths, alignment))
    return list(dict.fromkeys(timings))


def command(
    timing: Timing, source: SourceMotion, height: float, horizon: int, *, uniform=False
) -> Candidate:
    if uniform:
        command_ticks, source_ticks = (0, sum(timing.lengths)), (0, source.knots[-1])
    else:
        command_ticks, source_ticks = (
            (0, *np.cumsum(timing.lengths)),
            (0, *source.knots),
        )
    samples = np.interp(np.arange(horizon), command_ticks, source_ticks)
    lower = samples.astype(int)
    upper = np.minimum(lower + 1, len(source.actions) - 1)
    fraction = (samples - lower)[:, None]
    actions = (1.0 - fraction) * source.actions[lower] + fraction * source.actions[
        upper
    ]
    first, second, _ = source.knots
    weight = np.clip((samples - first + 10) / (second - first + 10), 0.0, 1.0)
    offset = timing.alignment * (height - source.board_height) * source.height_jacobian
    actions += weight[:, None] * offset
    return Candidate(
        timing.episode,
        source.knots[-1] / sum(timing.lengths),
        np.clip(actions, -1.0, 1.0),
    )


class HammerSearch:
    def __init__(self, base, threads: int):
        self.base = base
        self.pool = Rollout(nthread=threads)
        self.workers = [mujoco.MjData(base.model) for _ in range(threads)]

    def close(self) -> None:
        self.pool.close()

    def predict(self, candidates: list[Candidate], progress=None) -> np.ndarray:
        base = self.base
        model, data = base.model, base.data
        spec = mujoco.mjtState.mjSTATE_FULLPHYSICS
        state = np.empty(mujoco.mj_stateSize(model, spec))
        mujoco.mj_getState(model, data, state, spec)
        nail = int(model.joint("nail_dir").qposadr[0])
        initial_gap = np.linalg.norm(
            data.site_xpos[base.target_obj_site_id] - data.site_xpos[base.goal_site_id]
        )
        goal = data.qpos[nail] + initial_gap
        # MuJoCo's post-step sites use the pose preceding the last substep.
        last_site_pose = base.frame_skip - 2
        batches = []
        for start in range(0, len(candidates), 60):
            actions = np.stack(
                [candidate.actions for candidate in candidates[start : start + 60]]
            )
            control = np.repeat(
                base.act_mean + actions * base.act_rng, base.frame_skip, axis=1
            )
            steps, _ = self.pool.rollout(
                model,
                self.workers,
                state,
                control,
                initial_warmstart=data.qacc_warmstart,
            )
            nail_positions = steps[:, last_site_pose :: base.frame_skip, 1 + nail]
            reached = np.sum(np.abs(nail_positions - goal) < 0.01, axis=1)
            horizon = base.dt * actions.shape[1]
            valid = np.isfinite(steps).all(axis=(1, 2)) & np.isclose(
                steps[:, -1, 0] - state[0], horizon
            )
            batch = np.column_stack(
                (reached, nail_positions.max(axis=1), nail_positions.sum(axis=1))
            )
            batch[~valid, :] = -1.0
            batches.append(batch)
            if progress is not None:
                best = int(max(0, max(row[:, 0].max() for row in batches)))
                progress(
                    min(start + len(batch), len(candidates)), len(candidates), best
                )
        return np.concatenate(batches)


def _height(base) -> float:
    return float(base.model.body_pos[base.target_body_id, 2])


def _best(scores: np.ndarray) -> int:
    return int(np.lexsort(tuple(scores[:, index] for index in (2, 1, 0)))[-1])


def read_archive(
    release: Path, audit: Path, metadata: dict
) -> tuple[dict, list[Timing]]:
    archive = json.loads(release.read_text())
    if (
        archive["schema"] != 1
        or archive["dataset_sha256"] != metadata["sha256"]
        or archive["audit_sha256"] != hashlib.sha256(audit.read_bytes()).hexdigest()
    ):
        raise ValueError(
            "Hammer timing archive does not match the current dataset and commissioning report"
        )
    templates = [
        Timing(row["episode"], tuple(row["lengths"]), row["alignment"])
        for row in archive["templates"]
    ]
    return archive, templates


def nearest_timing(archive: dict, height: float) -> int:
    return int(
        min(
            archive["calibration"], key=lambda row: abs(row["board_height_m"] - height)
        )["retained_index"]
    )


def fit(data_dir: Path, audit: Path, output: Path, threads: int, budget: int) -> dict:
    require_commissioning(audit)
    metadata, episodes = load("hammer", data_dir)
    with make("hammer") as env:
        sources = source_motions(env.unwrapped, episodes)
        bank = motion_bank(sources)
        search = HammerSearch(env.unwrapped, threads)
        anchor_heights, evaluations = [], []
        try:
            for seed in CALIBRATION_SEEDS:
                env.reset(seed=seed)
                height = _height(env.unwrapped)
                candidates = [
                    command(
                        timing,
                        sources[timing.episode],
                        height,
                        env.spec.max_episode_steps,
                    )
                    for timing in bank
                ]
                scores = search.predict(candidates)
                anchor_heights.append(height)
                evaluations.append(scores)
                best = _best(scores)
                print(
                    f"Hammer calibration {seed} at {height:.3f} m: {scores[best, 0]:.0f} goal ticks",
                    flush=True,
                )
        finally:
            search.close()

    measures = np.stack(evaluations, axis=1)
    nearest = [_best(row) for row in evaluations]
    selected = list(dict.fromkeys(nearest))
    ticks = measures[:, :, 0]
    benefits = (ticks >= 20) + np.maximum(0.0, ticks) / env.spec.max_episode_steps
    coverage = benefits[selected].max(axis=0)
    while len(selected) < min(budget, len(bank)):
        gains = np.maximum(benefits - coverage, 0.0).sum(axis=1)
        gains[selected] = -1.0
        index = int(np.argmax(gains))
        selected.append(index)
        coverage = np.maximum(coverage, benefits[index])
    archive = {
        "schema": 1,
        "dataset": metadata["source"],
        "dataset_sha256": metadata["sha256"],
        "audit_sha256": hashlib.sha256(audit.read_bytes()).hexdigest(),
        "full_timing_bank": len(bank),
        "calibration": [
            {
                "seed": seed,
                "board_height_m": height,
                "retained_index": selected.index(index),
                "predicted_goal_ticks": int(ticks[index, col]),
            }
            for col, (seed, height, index) in enumerate(
                zip(CALIBRATION_SEEDS, anchor_heights, nearest, strict=True)
            )
        ],
        "templates": [
            {
                **asdict(bank[index]),
                "calibration_goal_ticks": ticks[index].astype(int).tolist(),
            }
            for index in selected
        ],
    }
    write_report(output, archive)
    return archive


def contact_audit(base, controls: np.ndarray) -> dict:
    """Replay the issued commands in isolation and inspect every 2 ms contact."""
    model = base.model
    data = mujoco.MjData(model)
    mujoco.mj_copyData(data, model, base.data)
    nail = model.body("nail").id
    head = model.geom("head").id
    nail_joint = int(model.joint("nail_dir").qposadr[0])
    digits = {model.body("forearm").id}
    for body, parent in enumerate(model.body_parentid):
        if int(parent) in digits:
            digits.add(body)
    start = data.qpos[nail_joint]
    steps_at_goal, tool_steps, hand_steps = 0, 0, 0
    impulse = 0.0
    contact_force = np.zeros(6)
    for action in controls:
        data.ctrl[:] = base.act_mean + action * base.act_rng
        for _ in range(base.frame_skip):
            mujoco.mj_step(model, data)
            tool_contact, hand_contact = False, False
            for index in range(data.ncon):
                contact = data.contact[index]
                a, b = contact.geom
                if model.geom_bodyid[b] == nail:
                    a, b = b, a
                if model.geom_bodyid[a] != nail or contact.efc_address < 0:
                    continue
                if b == head:
                    mujoco.mj_contactForce(model, data, index, contact_force)
                    impulse += max(0.0, contact_force[0]) * model.opt.timestep
                    tool_contact = True
                hand_contact |= int(model.geom_bodyid[b]) in digits
            tool_steps += tool_contact
            hand_steps += hand_contact
        gap = (
            data.site_xpos[base.goal_site_id] - data.site_xpos[base.target_obj_site_id]
        )
        steps_at_goal += bool(np.linalg.norm(gap) < 0.01)
    return {
        "audited_goal_ticks": steps_at_goal,
        "tool_nail_contact_substeps": tool_steps,
        "direct_hand_nail_contact_substeps": hand_steps,
        "tool_nail_normal_impulse_ns": impulse,
        "terminal_nail_travel_m": float(data.qpos[nail_joint] - start),
        "warnings": int(data.warning.number.sum()),
    }


def experiment(
    data_dir: Path,
    audit: Path,
    release: Path,
    seeds: tuple[int, ...],
    output: Path,
    threads: int,
) -> dict:
    require_commissioning(audit)
    if set(seeds) & (set(CALIBRATION_SEEDS) | set(TEST_SEEDS)):
        raise ValueError("Use a fresh seed cohort for Hammer timing evaluation")
    metadata, episodes = load("hammer", data_dir)
    archive, templates = read_archive(release, audit, metadata)
    trials = []
    with make("hammer") as env, make("hammer") as shadow:
        sources = source_motions(shadow.unwrapped, episodes)
        search = HammerSearch(shadow.unwrapped, threads)
        try:
            for seed in seeds:
                order = np.roll(MODES, seed % len(MODES))
                for mode in order:
                    observation, _ = env.reset(seed=seed)
                    base = env.unwrapped
                    height = _height(base)
                    started = perf_counter_ns()
                    index = nearest_timing(archive, height)
                    predicted = None
                    count = 0
                    if mode == "phase-search":
                        shadow.reset(seed=seed)
                        candidates = [
                            command(
                                timing,
                                sources[timing.episode],
                                height,
                                env.spec.max_episode_steps,
                            )
                            for timing in templates
                        ]
                        scores = search.predict(candidates)
                        count = len(candidates)
                        index = _best(scores)
                        candidate = candidates[index]
                        predicted = int(scores[index, 0])
                    else:
                        timing = templates[index]
                        candidate = command(
                            timing,
                            sources[timing.episode],
                            height,
                            env.spec.max_episode_steps,
                            uniform=mode == "uniform-nearest",
                        )
                    prepare_ms = (perf_counter_ns() - started) / 1e6
                    result = execute_candidate(env, candidate, observation, seed)
                    if (
                        predicted is not None
                        and predicted != result["successful_ticks"]
                    ):
                        raise RuntimeError(
                            f"Hammer prediction and native score disagree on seed {seed}"
                        )
                    shadow.reset(seed=seed)
                    contacts = contact_audit(shadow.unwrapped, candidate.actions)
                    if contacts["audited_goal_ticks"] != result["successful_ticks"]:
                        raise RuntimeError(
                            f"Hammer substep contact audit and native score disagree on seed {seed}"
                        )
                    assisted = (
                        contacts["tool_nail_contact_substeps"] > 0
                        and contacts["direct_hand_nail_contact_substeps"] == 0
                    )
                    trials.append(
                        {
                            **result,
                            "mode": str(mode),
                            "board_height_m": height,
                            "template": asdict(templates[index]),
                            "candidate_predictions": count,
                            "predicted_successful_ticks": predicted,
                            "prepare_ms": prepare_ms,
                            "contact_audit": contacts,
                            "tool_verified_success": assisted
                            and result["successful_ticks"] >= 20,
                        }
                    )
                print(
                    f"Hammer {seed}: "
                    + ", ".join(
                        f"{row['mode']} {row['successful_ticks']}"
                        for row in trials[-len(MODES) :]
                    ),
                    flush=True,
                )
        finally:
            search.close()
    groups = {}
    for mode in MODES:
        rows = [row for row in trials if row["mode"] == mode]
        groups[mode] = {
            "n": len(rows),
            "native_qualifying": sum(row["successful_ticks"] >= 20 for row in rows),
            "tool_verified_qualifying": sum(
                row["tool_verified_success"] for row in rows
            ),
            "median_prepare_ms": median(row["prepare_ms"] for row in rows),
            "median_execution_p99_us": median(row["execution_p99_us"] for row in rows),
            "execution_overruns": sum(row["execution_overruns"] for row in rows),
        }
    report = {
        "environment": "AdroitHandHammer-v2",
        "scope": "one execution per mode and seed with an independent tool-contact audit",
        "dataset": metadata["source"],
        "timing_release": str(release),
        "release_sha256": hashlib.sha256(release.read_bytes()).hexdigest(),
        "test_seeds": seeds,
        "groups": groups,
        "trials": trials,
    }
    write_report(output, report)
    return report
