"""Separate continuous tracking from contact-triggered changes of policy."""

from pathlib import Path
from statistics import median
from time import perf_counter_ns

import mujoco
import numpy as np

from .demos import load, success_metrics
from .model import FINGERS, make
from .planning import Prediction, catalog, compress, select_plan
from .policy import Controller, Experience, Recipe
from .validate import require_commissioning, write_report

PULSE_FORCE_N = {"lateral-pulse": 4.5, "moderate-lift": 12.0, "strong-lift": 20.0}
CONDITIONS = ("nominal", "gradual-load", *PULSE_FORCE_N)
POLICIES = ("plan", "tracking", "contact")
LOAD_START, LOAD_FULL, LOAD_STOP = 55, 90, 155
PULSE_START, PULSE_STOP = 75, 80


class PenContact:
    def __init__(self, model: mujoco.MjModel):
        self.object = model.geom("pen").id
        self.digits = np.full(model.ngeom, -1, dtype=int)
        for geom in range(model.ngeom):
            name = model.geom(geom).name
            if name.startswith("C_"):
                code = name[2:4]
                if code in FINGERS:
                    self.digits[geom] = tuple(FINGERS).index(code)

    def count(self, data: mujoco.MjData) -> int:
        pairs = data.contact.geom
        others = np.concatenate((pairs[pairs[:, 0] == self.object, 1], pairs[pairs[:, 1] == self.object, 0]))
        fingers = self.digits[others]
        return len(np.unique(fingers[fingers >= 0]))


def _load(condition: str, tick: int, weight: float, direction: float) -> tuple[float, float, float]:
    if condition == "gradual-load" and LOAD_START <= tick < LOAD_STOP:
        fraction = min(1.0, (tick - LOAD_START) / (LOAD_FULL - LOAD_START))
        return 0.0, 0.0, -0.50 * weight * fraction
    if condition in PULSE_FORCE_N and PULSE_START <= tick < PULSE_STOP:
        strength = PULSE_FORCE_N[condition]
        return (strength * direction, 0.0, 0.0) if condition == "lateral-pulse" else (0.0, 0.0, strength)
    return 0.0, 0.0, 0.0


def _nominal_support(twin, prediction: Prediction, seed: int) -> np.ndarray:
    twin.reset(seed=seed)
    base = twin.unwrapped
    pen = PenContact(base.model)
    contacts = [pen.count(base.data)]
    for action in prediction.candidate.actions:
        twin.step(action)
        contacts.append(pen.count(base.data))
    return np.asarray(contacts)


class Response:
    def __init__(self, base, memory: Experience):
        self.base = base
        self.pen = PenContact(base.model)
        self.scratch = mujoco.MjData(base.model)
        self.retrieval = Controller(memory, "feedback", Recipe(4, 0.34, 0.3), base.act_rng)
        self.absent = self.stable = self.switches = 0
        self.rescue = False

    def choose(self, observation, prediction, tick, contact_count, expected, tracked):
        separation = np.linalg.norm(observation[24:27] - prediction.observation[tick, 24:27])
        inconsistent = expected >= 2 and contact_count == 0 and separation > 0.012
        self.absent = self.absent + 1 if inconsistent else 0
        self.stable = self.stable + 1 if contact_count >= 2 else 0
        if not self.rescue and self.absent >= 2 and observation[26] > 0.10:
            self.rescue = True
            self.switches += 1
        if self.rescue and (self.stable >= 3 or observation[26] < 0.075):
            self.rescue = False
            self.switches += 1
        if not self.rescue:
            return tracked
        actions = prediction.candidate.actions
        borrowed = self.retrieval.act(observation, tick)
        bounds = (
            tracked,
            actions[max(0, tick - 8)],
            actions[min(len(actions) - 1, tick + 8)],
            borrowed,
            (tracked + borrowed) / 2,
        )
        return max(
            bounds,
            key=lambda action: self._estimate(
                action, observation[36:39], observation[24:27] - observation[39:42]
            ),
        )

    def _estimate(self, action: np.ndarray, desired_axis: np.ndarray, desired_pos: np.ndarray) -> float:
        base = self.base
        data = self.scratch
        mujoco.mj_copyData(data, base.model, base.data)
        # Roll the candidates forward without knowledge of future experimental forces.
        data.xfrc_applied[:] = 0.0
        data.ctrl[:] = base.act_mean + action * base.act_rng
        mujoco.mj_step(base.model, data, nstep=2 * base.frame_skip)
        position = data.xpos[base.obj_body_id]
        axis = (data.site_xpos[base.obj_t_site_id] - data.site_xpos[base.obj_b_site_id]) / base.pen_length
        return (
            0.4 * self.pen.count(data)
            + 2.5 * position[2]
            - 12.0 * np.linalg.norm(position - desired_pos)
            + 1.8 * float(axis @ desired_axis)
            + 0.15 * data.qvel[-4]
        )


def disturbed_rollout(env, prediction, supports, memory, seed, condition, policy, publish=None) -> dict:
    observation, _ = env.reset(seed=seed)
    base = env.unwrapped
    response = Response(base, memory)
    object_weight = float(base.model.body_mass[base.obj_body_id] * abs(base.model.opt.gravity[2]))
    direction = 1.0 if seed % 2 else -1.0
    timings, success = [], []
    zero_support_ticks, recovery_ticks = 0, 0
    maximum_position_error = 0.0
    for tick, action in enumerate(prediction.candidate.actions):
        force = _load(condition, tick, object_weight, direction)
        base.data.xfrc_applied[base.obj_body_id, :3] = force
        before = perf_counter_ns()
        contact_count = response.pen.count(base.data)
        if policy != "plan":
            error = (prediction.observation[tick, :24] - observation[:24]) / base.act_rng
            action = np.clip(action + 0.34 * np.clip(error, -0.18, 0.18), -1, 1)
        if policy == "contact":
            action = response.choose(observation, prediction, tick, contact_count, supports[tick], action)
        acted = perf_counter_ns()
        observation, _, terminated, truncated, info = env.step(action)
        stepped = perf_counter_ns()
        timings.append(((acted - before) / 1000, (stepped - before) / 1000))
        success.append(info["success"])
        recovery_ticks += int(response.rescue)
        zero_support_ticks += int(tick >= LOAD_START and supports[tick] >= 2 and not contact_count)
        position_error = float(np.linalg.norm(observation[24:27] - prediction.observation[tick + 1, 24:27]))
        maximum_position_error = max(maximum_position_error, position_error)
        if publish is not None:
            publish(
                base,
                tick,
                "recover" if response.rescue else policy,
                response.pen.count(base.data),
                bool(info["success"]),
                force,
            )
        if terminated or truncated:
            break
    control, total = np.percentile(timings, 99, axis=0).tolist()
    post_start = LOAD_FULL if condition == "gradual-load" else PULSE_STOP
    post_stats = success_metrics(np.asarray(success[post_start:], dtype=bool))
    return {
        "seed": seed,
        "condition": condition,
        "policy": policy,
        **success_metrics(np.asarray(success, dtype=bool)),
        "post_event_successful_ticks": post_stats["successful_ticks"],
        "post_event_longest_success_streak": post_stats["longest_success_streak"],
        "recovery_switches": response.switches,
        "recovery_ticks": recovery_ticks,
        "unexpected_no_contact_ticks": zero_support_ticks,
        "maximum_prediction_position_error_m": maximum_position_error,
        "control_p99_us": control,
        "tick_p99_us": total,
        "overruns": sum(interval[1] > base.dt * 1e6 for interval in timings),
        "warnings": int(base.data.warning.number.sum()),
    }


def experiment(data: Path, audit: Path, seeds: tuple[int, ...], output: Path) -> dict:
    require_commissioning(audit)
    from .benchmark import CALIBRATION_SEEDS, TEST_SEEDS

    pilot_seeds = set(range(6201, 6221)) | set(range(6301, 6321))
    if set(seeds) & (set(CALIBRATION_SEEDS) | set(TEST_SEEDS) | pilot_seeds):
        raise ValueError(
            "Shift seeds must be disjoint from calibration, pilot, and nominal benchmarking seeds"
        )
    metadata, episodes = load("pen", data)
    memory = Experience("pen", [episode for episode in episodes if episode.episode % 5 != 4])
    rows = []
    with make("pen") as env, make("pen") as twin:
        candidates, coverage = compress(twin, catalog(episodes, env.spec.max_episode_steps), 8)
        for seed in seeds:
            chosen = select_plan(twin, candidates, seed)
            supports = _nominal_support(twin, chosen, seed)
            for condition in CONDITIONS:
                offset = seed % len(POLICIES)
                for name in POLICIES[offset:] + POLICIES[:offset]:
                    rows.append(disturbed_rollout(env, chosen, supports, memory, seed, condition, name))
            print(f"Finished Pen shift experiment on seed {seed}", flush=True)
    groups = []
    for condition in CONDITIONS:
        for policy in POLICIES:
            trials = [row for row in rows if row["condition"] == condition and row["policy"] == policy]
            groups.append(
                {
                    "condition": condition,
                    "policy": policy,
                    "n": len(trials),
                    "at_least_20_successful_ticks": sum(trial["successful_ticks"] >= 20 for trial in trials),
                    "at_least_20_post_event_goal_ticks": sum(
                        trial["post_event_successful_ticks"] >= 20 for trial in trials
                    ),
                    "at_least_20_post_event_consecutive_goal_ticks": sum(
                        trial["post_event_longest_success_streak"] >= 20 for trial in trials
                    ),
                    "trials_with_unexpected_no_contact": sum(
                        trial["unexpected_no_contact_ticks"] > 0 for trial in trials
                    ),
                    "trials_with_recovery_switch": sum(trial["recovery_switches"] > 0 for trial in trials),
                    "median_tick_p99_us": median(trial["tick_p99_us"] for trial in trials),
                    "maximum_tick_p99_us": max(trial["tick_p99_us"] for trial in trials),
                    "overruns": sum(trial["overruns"] for trial in trials),
                }
            )
    result = {
        "scope": "paired, simulator-only Pen trials with specified external-force interventions",
        "dataset": metadata["source"],
        "dataset_sha256": metadata["sha256"],
        "test_seeds": seeds,
        "policy_inputs": "official observation and native pen-to-finger contact pairs; recovery also uses a state clone",
        "disturbances": {
            "gradual-load": {
                "ramps_between_ticks": [LOAD_START, LOAD_FULL],
                "release_tick": LOAD_STOP,
                "downward_force_as_fraction_of_pen_weight": 0.5,
            },
            **{
                name: {
                    "active_ticks": [PULSE_START, PULSE_STOP - 1],
                    "force_n": force,
                    "direction": "positive x for odd seeds and negative x for even"
                    if name == "lateral-pulse"
                    else "positive z",
                }
                for name, force in PULSE_FORCE_N.items()
            },
        },
        "catalog": [
            {"episode": item.episode, "speed": item.speed, "calibration_goal_ticks": hits}
            for item, hits in zip(candidates, coverage, strict=True)
        ],
        "groups": groups,
        "trials": rows,
    }
    write_report(output, result)
    return result
