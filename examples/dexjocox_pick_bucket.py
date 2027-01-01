"""Measure native Pick Bucket transfer with the released H30/execute8 loop."""

import argparse
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from dexjocox_native import (
    episode_journal,
    report_json,
    runtime_imports,
    spaced,
    training_cells,
)
from scipy.spatial.transform import Rotation

TASK = "pick_bucket"
MODES = ("raw", "food-frame", "two-frame")


def object_frames(runtime):
    names = ("boxed_food_0_freejoint", "bucket_root")
    return np.array([runtime.d.jnt(name).qpos for name in names])


class BucketEvents:
    """Measure the same physical events in source and test replays."""

    def __init__(self, runtime):
        from dexjoco.benchmark6.single_teacher import payload_ready_for_handle

        self.runtime = runtime
        self.ready_for_handle = payload_ready_for_handle
        self.reset_height = float(runtime.d.body("boxed_food_0").xpos[2])
        self.sites = [runtime.m.site(f"bucket_ref_{index}").id for index in range(8)]
        self.ticks = self.support_streak = 0
        self.max_food_lift = self.max_bucket_lift = 0.0
        self.first_food_lift = self.first_inside = self.first_supported = None

    def observe(self):
        self.ticks += 1
        env, data = self.runtime.e, self.runtime.d
        food = data.body("boxed_food_0").xpos
        food_lift = float(food[2] - self.reset_height)
        bottom = data.site_xpos[env._bucket_bottom_site_ids, 2]
        bucket_lift = float(np.min(bottom - env._bucket_bottom_z0))
        self.max_food_lift = max(self.max_food_lift, food_lift)
        self.max_bucket_lift = max(self.max_bucket_lift, bucket_lift)
        if self.first_food_lift is None and food_lift >= 0.035:
            self.first_food_lift = self.ticks
        bounds = data.site_xpos[self.sites]
        if self.first_inside is None and np.all(
            (food >= bounds.min(axis=0)) & (food <= bounds.max(axis=0))
        ):
            self.first_inside = self.ticks
        if self.first_supported is None and self.first_inside is not None:
            supported = self.ready_for_handle(env)
            self.support_streak = self.support_streak + 1 if supported else 0
            if self.support_streak == 5:
                self.first_supported = self.ticks - 4

    def summary(self):
        return {
            "food_lift_step": self.first_food_lift,
            "box_inside_step": self.first_inside,
            "box_supported_and_clear_step": self.first_supported,
            "max_food_lift_m": self.max_food_lift,
            "max_minimum_bucket_lift_m": self.max_bucket_lift,
        }


def replay_source(job):
    from audit_dexlatent_validation_replay import commands, initial_error, step
    from episode_validation import load_validated_episode
    from runtime import CONTRACTS, Runtime

    bundle, row = job
    hand, seed = row["hand"], row["seed"]
    states, actions = load_validated_episode(bundle, row, CONTRACTS[f"{TASK}/{hand}"])
    runtime = Runtime(TASK, hand, seed, "arm40_v1", render=False)
    try:
        reset_error = initial_error(runtime, states[0])
        if reset_error > 2e-5:
            raise ValueError(
                f"Released reset state mismatch for {hand}/{row['scene_id']}"
            )
        frames = object_frames(runtime)
        events = BucketEvents(runtime)
        success = False
        for action in actions:
            info, terminated, truncated = step(runtime, commands(runtime, action))
            events.observe()
            success = bool(info.get("succeed", False))
            if success or terminated or truncated:
                break
        return {
            "episode": row,
            "reset_anchors_xyz_wxyz": frames.tolist(),
            "initial_robot_state_max_abs_error": reset_error,
            "executed_source_steps": events.ticks,
            "recorded_steps": len(actions),
            "native_success": success,
            **events.summary(),
        }
    finally:
        runtime.close()


def fit(upstream, dataset, output, hands, count, workers):
    bundle = dataset / "bundle"
    cells = training_cells(bundle, [TASK], hands)
    rows = [row for cell in cells.values() for row in spaced(cell, count)]
    results = []
    with ProcessPoolExecutor(
        max_workers=workers, initializer=runtime_imports, initargs=(upstream,)
    ) as pool:
        for future in as_completed(
            [pool.submit(replay_source, (bundle, row)) for row in rows]
        ):
            result = future.result()
            results.append(result)
            episode = result["episode"]
            print(
                f"source {len(results)}/{len(rows)} {episode['hand']}/{episode['scene_id']} "
                f"goal={result['native_success']} lift={result['food_lift_step']} "
                f"inside={result['box_inside_step']} support={result['box_supported_and_clear_step']}",
                flush=True,
            )
    results.sort(key=lambda row: (row["episode"]["hand"], row["episode"]["scene_id"]))
    report_json(
        output,
        {
            "scope": "Calibration with the pinned DexJoCo-X training split and stock Pick Bucket physics",
            "data_provenance": json.loads((dataset / "provenance.json").read_bytes()),
            "sources": results,
        },
    )


def phase_bounds(source):
    start = source["food_lift_step"]
    inside = source["box_inside_step"]
    if start is None or inside is None or inside - start < 5:
        raise ValueError(
            "A Pick Bucket source requires ordered lift and transport events"
        )
    return start, min(start + 35, inside)


def usable(source):
    lift, inside = source["food_lift_step"], source["box_inside_step"]
    return (
        source["native_success"]
        and lift is not None
        and inside is not None
        and inside - lift >= 5
    )


def choose_source(sources, frames):
    def distance(source):
        previous = np.asarray(source["reset_anchors_xyz_wxyz"])
        rotation = Rotation.from_quat(frames[:, 3:], scalar_first=True)
        reference = Rotation.from_quat(previous[:, 3:], scalar_first=True)
        translation = np.linalg.norm(frames[:, :3] - previous[:, :3], axis=1)
        pose_error = translation + 0.08 * (rotation * reference.inv()).magnitude()
        return float(np.linalg.norm(pose_error))

    return min(sources, key=distance)


def smoothstep(value):
    value = np.clip(value, 0, 1)
    return value * value * (3 - 2 * value)


def register_motion(states, actions, previous, frames, bounds, two_frames):
    source_rot = Rotation.from_quat(states[:, 3:7], scalar_first=True)
    delta = (
        Rotation.from_quat(frames[:, 3:], scalar_first=True)
        * Rotation.from_quat(previous[:, 3:], scalar_first=True).inv()
    )
    start, finish = bounds
    tick = np.arange(len(states), dtype=float)
    mix = (
        smoothstep((tick - start) / (finish - start))
        if two_frames
        else np.zeros_like(tick)
    )
    warm = smoothstep(tick / 12)
    from_food = frames[0, :3] + delta[0].apply(states[:, :3] - previous[0, :3])
    from_basket = frames[1, :3] + delta[1].apply(states[:, :3] - previous[1, :3])
    shifted = from_food + mix[:, None] * (from_basket - from_food)
    desired_position = states[:, :3] + warm[:, None] * (shifted - states[:, :3])
    blended = delta[0] * Rotation.from_rotvec(
        mix[:, None] * (delta[0].inv() * delta[1]).as_rotvec()
    )
    alignment = Rotation.from_rotvec(warm[:, None] * blended.as_rotvec())
    transformed = actions.copy()
    transformed[:, :3] = alignment.apply(actions[:, :3])
    transformed[:, 3:6] = alignment.apply(actions[:, 3:6])
    return desired_position, alignment * source_rot, transformed


class ChunkPolicy:
    """Keep the released finger commands and update bounded wrist tracking."""

    def __init__(self, physical, expected, prediction_horizon, execution_horizon):
        self.physical = physical
        self.expected = expected
        self.offsets = np.arange(prediction_horizon)
        self.execution_horizon = execution_horizon
        self.index = 0

    def __call__(self, observation):
        indices = self.index + self.offsets
        actions = self.physical[np.minimum(indices, len(self.physical) - 1)].copy()
        actions[indices >= len(self.physical), :6] = 0
        if self.expected is not None:
            positions, rotations = self.expected
            current = min(self.index, len(positions) - 1)
            actual = observation["state"]
            error_xyz = positions[current] - actual[:3]
            error_rot = (
                rotations[current] * Rotation.from_rotvec(actual[3:6]).inv()
            ).as_rotvec()
            actions[:, :6] += (
                0.8 ** self.offsets[:, None] * np.r_[0.35 * error_xyz, 0.25 * error_rot]
            )
        self.index += self.execution_horizon
        return actions


class ObservedRuntime:
    def __init__(self, runtime, events):
        self.runtime = runtime
        self.events = events

    def observation(self):
        return self.runtime.observation()

    def step(self, action):
        outcome = self.runtime.step(action)
        self.events.observe()
        return outcome


def run_pair(job):
    from dexjoco.autocollect.verifiers import PickBucketLiftVerifier
    from episode_validation import load_validated_episode
    from execution_contract import rollout
    from runtime import CONTRACTS, PROTOCOL, Runtime

    bundle, hand, index, sources, modes, extra_ticks = job
    scene_seed = PROTOCOL["test_scene_seeds"][TASK][index]
    policy_seed = PROTOCOL["policy_seeds"][TASK][index]
    prediction_horizon, execution_horizon = (
        PROTOCOL["action_horizon"],
        PROTOCOL["execution_horizon"],
    )
    if scene_seed in {source["episode"]["seed"] for source in sources}:
        raise ValueError("Evaluation scene overlaps the fitted motion bank")
    frames = source = states = physical = None
    reset_digest = None
    outcomes = []
    for mode in modes:
        runtime = Runtime(TASK, hand, scene_seed, "arm40_v1", render=False)
        try:
            reset_state = np.r_[runtime.d.qpos, runtime.d.qvel, runtime.d.ctrl]
            digest = hashlib.sha256(reset_state.tobytes()).hexdigest()
            if frames is None:
                reset_digest = digest
                start = time.perf_counter_ns()
                frames = object_frames(runtime)
                source = choose_source(sources, frames)
                states, actions = load_validated_episode(
                    bundle, source["episode"], CONTRACTS[f"{TASK}/{hand}"]
                )
                end = source["executed_source_steps"]
                states = states[:end, 0]
                physical = np.zeros((end, 80), dtype=np.float64)
                width = 6 + len(runtime.e._native_ctrl_ids["right"])
                physical[:, :width] = actions[:end, 0, :width]
                selection_ms = (time.perf_counter_ns() - start) / 1e6
            elif reset_digest != digest:
                raise RuntimeError(
                    "Controls did not receive identical native reset states"
                )
            start = time.perf_counter_ns()
            expected, prepared = None, physical
            if mode != "raw":
                position, rotation, prepared = register_motion(
                    states,
                    physical,
                    np.asarray(source["reset_anchors_xyz_wxyz"]),
                    frames,
                    phase_bounds(source),
                    mode == "two-frame",
                )
                expected = position, rotation
            policy = ChunkPolicy(
                prepared, expected, prediction_horizon, execution_horizon
            )
            prepare_ms = (time.perf_counter_ns() - start) / 1e6
            horizon = min(
                int(runtime.e.contract["max_episode_steps"]),
                len(physical) + extra_ticks,
            )
            events = BucketEvents(runtime)
            result = rollout(
                ObservedRuntime(runtime, events),
                policy,
                np.random.default_rng(policy_seed),
                horizon,
                action_horizon=prediction_horizon,
                execute=execution_horizon,
            )
            verification = PickBucketLiftVerifier().verify(runtime.e)
            if verification.success != result["success"]:
                raise RuntimeError(
                    "Independent payload-and-lift verifier disagrees with task outcome"
                )
            if not (
                np.isfinite(runtime.d.qpos).all() and np.isfinite(runtime.d.qvel).all()
            ):
                raise RuntimeError("Non-finite episode-end MuJoCo state")
            result["inference_p99_ms"] = float(
                np.percentile(result.pop("inference_latencies"), 99) * 1000
            )
            outcomes.append(
                {
                    "mode": mode,
                    "horizon": horizon,
                    "template_preparation_ms": prepare_ms,
                    **events.summary(),
                    **verification.metrics,
                    **result,
                }
            )
        finally:
            runtime.close()
    return {
        "hand": hand,
        "index": index,
        "scene_seed": scene_seed,
        "policy_seed": policy_seed,
        "source_scene": source["episode"]["scene_id"],
        "source_seed": source["episode"]["seed"],
        "source_tensor_sha256": source["episode"]["tensor_sha256"],
        "selection_and_load_ms": selection_ms,
        "reset_state_sha256": reset_digest,
        "reset_anchors_xyz_wxyz": frames.tolist(),
        "outcomes": outcomes,
    }


def evaluate(
    upstream,
    dataset,
    fit_file,
    output,
    hands,
    first,
    count,
    workers,
    extra_ticks,
    modes,
    resume,
):
    runtime_imports(upstream)
    from audit_native_replay import environment_fingerprint
    from reference_environment import reference_mismatches
    from runtime import PROTOCOL

    calibration = fit_file.read_bytes()
    archive = json.loads(calibration)
    bank = {}
    for source in archive["sources"]:
        hand = source["episode"]["hand"]
        if not hands or hand in hands:
            bank.setdefault(hand, [])
            if usable(source):
                bank[hand].append(source)
    rejected = sorted(hand for hand, sources in bank.items() if not sources)
    if not bank or rejected or (hands and set(hands) != set(bank)):
        raise ValueError(
            f"Each requested hand needs a successful calibration motion. Empty banks: {rejected}"
        )
    fingerprint = environment_fingerprint()
    jobs = [
        (dataset / "bundle", hand, index, sources, modes, extra_ticks)
        for hand, sources in sorted(bank.items())
        for index in range(first, first + count)
    ]
    keys = {(job[1], job[2]) for job in jobs}
    configuration = {
        "calibration_sha256": hashlib.sha256(calibration).hexdigest(),
        "policy_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "protocol_sha256": hashlib.sha256(
            (upstream / "evaluation/eval_protocol.json").read_bytes()
        ).hexdigest(),
        "episodes": sorted(keys),
        "modes": modes,
        "extra_ticks": extra_ticks,
        "environment": fingerprint,
    }
    with (
        episode_journal(output, resume, configuration) as (results, append),
        ProcessPoolExecutor(
            max_workers=workers, initializer=runtime_imports, initargs=(upstream,)
        ) as pool,
    ):
        seen = set()
        for row in results:
            hand, index = key = (row["hand"], row["index"])
            if (
                key not in keys
                or key in seen
                or row["scene_seed"] != PROTOCOL["test_scene_seeds"][TASK][index]
                or row["policy_seed"] != PROTOCOL["policy_seeds"][TASK][index]
                or tuple(r["mode"] for r in row["outcomes"]) != tuple(modes)
                or row["source_tensor_sha256"]
                not in {s["episode"]["tensor_sha256"] for s in bank[hand]}
            ):
                raise ValueError(
                    "Existing test records do not match the requested episode roster"
                )
            seen.add(key)
        for future in as_completed(
            [pool.submit(run_pair, job) for job in jobs if (job[1], job[2]) not in seen]
        ):
            row = future.result()
            results.append(row)
            append(row)
            scores = " ".join(
                f"{r['mode']}={int(r['success'])}" for r in row["outcomes"]
            )
            print(
                f"test {len(results)}/{len(jobs)} {row['hand']}/{row['index']} {scores}",
                flush=True,
            )
    results.sort(key=lambda row: (row["hand"], row["index"]))
    report_json(
        output,
        {
            "scope": "Privileged reset-state diagnostic on the published test seed schedule",
            "calibration_sha256": configuration["calibration_sha256"],
            "policy_source_sha256": configuration["policy_source_sha256"],
            "protocol_sha256": configuration["protocol_sha256"],
            "native_reference_environment_mismatches": reference_mismatches(
                fingerprint
            ),
            "environment": fingerprint,
            "usable_source_counts": {
                hand: len(rows) for hand, rows in sorted(bank.items())
            },
            "first_test_index": first,
            "test_count_per_hand": count,
            "extra_ticks": extra_ticks,
            "matched_scenes": len(results),
            "successes": {
                mode: sum(
                    r["mode"] == mode and r["success"]
                    for row in results
                    for r in row["outcomes"]
                )
                for mode in modes
            },
            "results": results,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "test"))
    parser.add_argument("upstream", type=Path)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fit-file", type=Path)
    parser.add_argument("--hands", nargs="+")
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    parser.add_argument("--first", type=int, default=50)
    parser.add_argument("--count", type=int, default=5)
    parser.add_argument("--extra-ticks", type=int, default=80)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if min(args.workers, args.count) < 1 or args.first < 0 or args.extra_ticks < 0:
        parser.error(
            "Use positive worker and episode counts and non-negative episode offsets"
        )
    if args.stage == "test" and (not args.fit_file or args.first + args.count > 150):
        parser.error(
            "Testing requires a fit file and a subset of the 150 official test indices"
        )
    if args.stage == "fit" and (args.count > 50 or args.resume):
        parser.error(
            "Fit accepts at most 50 training motions per hand and requires a fresh run"
        )
    if args.output.exists() or len(set(args.modes)) != len(args.modes):
        parser.error("Use a fresh output path and distinct controller modes")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.stage == "fit":
        fit(
            args.upstream.resolve(),
            args.dataset.resolve(),
            args.output,
            args.hands,
            args.count,
            args.workers,
        )
    else:
        evaluate(
            args.upstream.resolve(),
            args.dataset.resolve(),
            args.fit_file,
            args.output,
            args.hands,
            args.first,
            args.count,
            args.workers,
            args.extra_ticks,
            args.modes,
            args.resume,
        )


if __name__ == "__main__":
    main()
