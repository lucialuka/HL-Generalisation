"""Render a checked native Pick Bucket test from its saved motion and reset."""

import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
from dexjocox_native import report_json, runtime_imports
from dexjocox_pick_bucket import (
    MODES,
    TASK,
    BucketEvents,
    ChunkPolicy,
    ObservedRuntime,
    object_frames,
    phase_bounds,
    register_motion,
)
from dexterity_video import recording, view


class RecordedRuntime(ObservedRuntime):
    def __init__(self, runtime, events, frame):
        super().__init__(runtime, events)
        self.frame = frame

    def step(self, action):
        outcome = super().step(action)
        self.frame(self.runtime.d)
        return outcome


def selected_trial(report, hand, index):
    content = report.read_text()
    rows = (
        [json.loads(line) for line in content.splitlines()]
        if report.suffix == ".jsonl"
        else json.loads(content)["results"]
    )
    matches = [row for row in rows if (row["hand"], row["index"]) == (hand, index)]
    if len(matches) != 1:
        raise ValueError(f"Expected a completed test trial for {hand}/{index}")
    return matches[0]


def record(args):
    runtime_imports(args.upstream.resolve(), render=True)
    from episode_validation import load_validated_episode
    from execution_contract import rollout
    from runtime import CONTRACTS, PROTOCOL, Runtime

    trial = selected_trial(args.report, args.hand, args.index)
    reference = next(row for row in trial["outcomes"] if row["mode"] == args.mode)
    fit = json.loads(args.calibration.read_bytes())
    source = next(
        row
        for row in fit["sources"]
        if row["episode"]["tensor_sha256"] == trial["source_tensor_sha256"]
    )
    states, actions = load_validated_episode(
        args.dataset / "bundle", source["episode"], CONTRACTS[f"{TASK}/{args.hand}"]
    )
    runtime = Runtime(TASK, args.hand, trial["scene_seed"], "arm40_v1", render=False)
    try:
        reset = np.r_[runtime.d.qpos, runtime.d.qvel, runtime.d.ctrl]
        if hashlib.sha256(reset.tobytes()).hexdigest() != trial["reset_state_sha256"]:
            raise ValueError("The render cannot reproduce the scored simulation reset")
        frames = object_frames(runtime)
        end = source["executed_source_steps"]
        width = 6 + len(runtime.e._native_ctrl_ids["right"])
        motion = np.zeros((end, PROTOCOL["action_dim"]), dtype=np.float64)
        motion[:, :width] = actions[:end, 0, :width]
        expected = None
        if args.mode != "raw":
            position, rotation, motion = register_motion(
                states[:end, 0],
                motion,
                np.asarray(source["reset_anchors_xyz_wxyz"]),
                frames,
                phase_bounds(source),
                args.mode == "two-frame",
            )
            expected = position, rotation
        predict, execute = PROTOCOL["action_horizon"], PROTOCOL["execution_horizon"]
        policy = ChunkPolicy(motion, expected, predict, execute)
        events = BucketEvents(runtime)
        target = frames[:, :3].mean(axis=0) + [0.0, 0.0, args.camera_height]
        camera = view(target, args.distance, args.azimuth, -23)
        opts = mujoco.MjvOption()
        fps = round(1.0 / PROTOCOL["control_dt"])
        with recording(runtime.m, args.output, camera, opts, fps=fps) as frame:
            frame(runtime.d, "start.png")
            result = rollout(
                RecordedRuntime(runtime, events, frame),
                policy,
                np.random.default_rng(trial["policy_seed"]),
                reference["horizon"],
                action_horizon=predict,
                execute=execute,
            )
            frame(runtime.d, "finish.png")
        result.update(events.summary())
        for key in (
            "success",
            "steps",
            "clipped_coordinates",
            "food_lift_step",
            "box_inside_step",
            "box_supported_and_clear_step",
            "max_minimum_bucket_lift_m",
        ):
            if result[key] != reference[key]:
                raise ValueError(f"Rendering changed the scored outcome field {key}")
        report_json(
            args.output / "replay.json",
            {
                "task": TASK,
                "hand": args.hand,
                "test_index": args.index,
                "scene_seed": trial["scene_seed"],
                "policy_seed": trial["policy_seed"],
                "mode": args.mode,
                "source_tensor_sha256": trial["source_tensor_sha256"],
                "reset_state_sha256": trial["reset_state_sha256"],
                "verified_against_test": True,
                **{
                    key: value
                    for key, value in result.items()
                    if key != "inference_latencies"
                },
            },
        )
    finally:
        runtime.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream", type=Path)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--hand", default="allegro")
    parser.add_argument("--index", type=int, required=True)
    parser.add_argument("--mode", choices=MODES, default="two-frame")
    parser.add_argument("--azimuth", type=float, default=138)
    parser.add_argument("--distance", type=float, default=1.20)
    parser.add_argument("--camera-height", type=float, default=0.25)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh directory for the replay")
    record(args)


if __name__ == "__main__":
    main()
