"""Run native Pick Bucket from RGB and robot state on matched published seeds."""

import argparse
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from pathlib import Path

import numpy as np
from dexjocox_native import episode_journal, report_json, runtime_imports
from dexjocox_pick_bucket import (
    TASK,
    BucketEvents,
    ChunkPolicy,
    ObservedRuntime,
    choose_source,
    phase_bounds,
    register_motion,
    usable,
)
from dexjocox_vision import PoseEstimator
from scipy.spatial.transform import Rotation


class CameraPolicy:
    def __init__(self, estimator, sources, motions, protocol):
        self.estimator = estimator
        self.sources = sources
        self.motions = motions
        self.protocol = protocol
        self.motion = None

    def __call__(self, observation):
        if self.motion is None:
            self.frames, self.residual = self.estimator.estimate(observation["base"])
            self.source = choose_source(self.sources, self.frames)
            states, actions = self.motions[self.source["episode"]["tensor_sha256"]]
            position, orientation, action = register_motion(
                states,
                actions,
                np.asarray(self.source["reset_anchors_xyz_wxyz"]),
                self.frames,
                phase_bounds(self.source),
                True,
            )
            self.motion = ChunkPolicy(
                action,
                (position, orientation),
                self.protocol["action_horizon"],
                self.protocol["execution_horizon"],
            )
        return self.motion(observation)


def run_trial(job):
    from dexjoco.autocollect.verifiers import PickBucketLiftVerifier
    from episode_validation import load_validated_episode
    from execution_contract import rollout
    from runtime import CONTRACTS, PROTOCOL, Runtime

    bundle, row, sources, calibration = job
    hand = row["hand"]
    contract = CONTRACTS[f"{TASK}/{hand}"]
    motions = {}
    for source in sources:
        episode = source["episode"]
        state, action = load_validated_episode(bundle, episode, contract)
        length = source["executed_source_steps"]
        width = 6 + len(contract["actuator_names"]["right"])
        physical = np.zeros((length, PROTOCOL["action_dim"]), dtype=np.float64)
        physical[:, :width] = action[:length, 0, :width]
        motions[episode["tensor_sha256"]] = state[:length, 0], physical
    estimator = PoseEstimator(calibration)
    runtime = Runtime(TASK, hand, row["scene_seed"], "arm40_v1", render=True)
    try:
        reset = np.r_[runtime.d.qpos, runtime.d.qvel, runtime.d.ctrl]
        if hashlib.sha256(reset.tobytes()).hexdigest() != row["reset_state_sha256"]:
            raise ValueError(
                "The paired oracle and RGB trials must share the native reset"
            )
        events = BucketEvents(runtime)
        policy = CameraPolicy(estimator, sources, motions, PROTOCOL)
        reference = next(
            result for result in row["outcomes"] if result["mode"] == "two-frame"
        )
        start = time.perf_counter()
        result = rollout(
            ObservedRuntime(runtime, events),
            policy,
            np.random.default_rng(row["policy_seed"]),
            reference["horizon"],
            action_horizon=PROTOCOL["action_horizon"],
            execute=PROTOCOL["execution_horizon"],
        )
        elapsed = time.perf_counter() - start
        verified = PickBucketLiftVerifier().verify(runtime.e)
        if verified.success != result["success"]:
            raise RuntimeError(
                "The native goal disagrees with the independent geometry verifier"
            )
        truth = np.asarray(row["reset_anchors_xyz_wxyz"])
        delta = (
            Rotation.from_quat(policy.frames[:, 3:], scalar_first=True)
            * Rotation.from_quat(truth[:, 3:], scalar_first=True).inv()
        )
        timings = result.pop("inference_latencies")
        return {
            "hand": hand,
            "index": row["index"],
            "scene_seed": row["scene_seed"],
            "oracle_success": reference["success"],
            "oracle_source": row["source_scene"],
            "rgb_source": policy.source["episode"]["scene_id"],
            "position_error_mm": (
                1000 * np.linalg.norm(truth[:, :3] - policy.frames[:, :3], axis=1)
            ).tolist(),
            "rotation_error_deg": np.rad2deg(delta.magnitude()).tolist(),
            "outline_residual_px": policy.residual,
            "horizon": reference["horizon"],
            "first_chunk_ms": timings[0] * 1000,
            "subsequent_chunk_p99_ms": float(
                np.percentile(timings[1:] or timings, 99) * 1000
            ),
            "simulation_and_policy_seconds": elapsed,
            **events.summary(),
            **result,
        }
    finally:
        runtime.close()


def evaluate(args):
    runtime_imports(args.upstream, render=True)
    from audit_native_replay import environment_fingerprint
    from reference_environment import reference_mismatches

    bindings = {
        name: hashlib.sha256(path.read_bytes()).hexdigest()
        for name, path in (
            ("oracle", args.oracle),
            ("calibration", args.calibration),
            ("bank", args.bank),
        )
    }
    rows = json.loads(args.oracle.read_bytes())["results"]
    rows = [row for row in rows if args.first <= row["index"] < args.first + args.count]
    banks = {}
    for source in json.loads(args.bank.read_bytes())["sources"]:
        if usable(source):
            banks.setdefault(source["episode"]["hand"], []).append(source)
    calibration = json.loads(args.calibration.read_bytes())
    fingerprint = environment_fingerprint()
    expected = {(row["hand"], row["index"]) for row in rows}
    if len(rows) != len(expected) or len(rows) != len(banks) * args.count:
        raise ValueError("Expected one matched reset per hand and requested test index")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    configuration = {
        "inputs_sha256": bindings,
        "first": args.first,
        "count": args.count,
        "environment": fingerprint,
    }
    with (
        episode_journal(args.output, args.resume, configuration) as (results, append),
        ProcessPoolExecutor(
            max_workers=args.workers,
            initializer=partial(runtime_imports, render=True),
            initargs=(args.upstream,),
        ) as pool,
    ):
        seen = {(p["hand"], p["index"]) for p in results}
        if len(seen) != len(results) or not seen <= expected:
            raise ValueError("The camera journal disagrees with the trial roster")
        jobs = [
            pool.submit(
                run_trial,
                (args.dataset / "bundle", row, banks[row["hand"]], calibration),
            )
            for row in rows
            if (row["hand"], row["index"]) not in seen
        ]
        for future in as_completed(jobs):
            outcome = future.result()
            append(outcome)
            results.append(outcome)
            print(
                f"{len(results)}/{len(rows)} {outcome['hand']}/{outcome['index']} success={outcome['success']}",
                flush=True,
            )
    results.sort(key=lambda row: (row["hand"], row["index"]))
    report_json(
        args.output,
        {
            "scope": "Native camera diagnostic using the released RGB and joint-state observation interface",
            "reference_environment_mismatches": reference_mismatches(fingerprint),
            "inputs_sha256": bindings,
            "pairs": len(results),
            "rgb_successes": sum(row["success"] for row in results),
            "oracle_successes": sum(row["oracle_success"] for row in results),
            "results": results,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("upstream", "dataset", "bank", "calibration", "oracle", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--first", type=int, default=50)
    parser.add_argument("--count", type=int, default=3)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    args.upstream = args.upstream.resolve()
    if min(args.count, args.workers) < 1 or args.first < 0:
        parser.error(
            "Choose positive trial and worker counts and a non-negative first index"
        )
    evaluate(args)


if __name__ == "__main__":
    main()
