"""Audit the released Unitree pen-spin reference clips and published scores."""

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

WRIST_TO_PALM_XYZW = [0.5, -0.5, 0.5, 0.5]


def inspect_clip(path, sha256, frame_dt):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != sha256:
            raise ValueError(f"Published motion digest differs for {path.name}")
    with np.load(path, allow_pickle=False) as archive:
        wrist, pen = archive["wrist_pose_w"], archive["object_pose_w"]
        fingers = archive["reference_qpos"]
    if (
        wrist.shape != pen.shape
        or wrist.shape != (len(fingers), 7)
        or fingers.shape[1] != 22
    ):
        raise ValueError(f"Misaligned released trajectory channels in {path.name}")
    palm = Rotation.from_quat(wrist[:, 3:], scalar_first=True) * Rotation.from_quat(
        WRIST_TO_PALM_XYZW
    )
    relative = palm.inv() * Rotation.from_quat(pen[:, 3:], scalar_first=True)
    axis = relative.apply([1.0, 0.0, 0.0])
    _, _, directions = np.linalg.svd(axis, full_matrices=False)
    normal = directions[-1].copy()
    normal *= np.sign(normal[np.argmax(np.abs(normal))])
    first = directions[0]
    second = np.cross(normal, first)
    plane = np.c_[axis @ first, axis @ second]
    valid = np.linalg.norm(plane, axis=1) >= 0.55
    phases = np.arctan2(plane[:, 1], plane[:, 0])
    delta = np.diff(phases, prepend=phases[0])
    delta = np.arctan2(np.sin(delta), np.cos(delta))
    best = (0.0, 0, 0)
    start = 0
    while start < len(phases):
        if not valid[start]:
            start += 1
            continue
        end = start + 1
        while end < len(phases) and valid[end] and abs(delta[end]) <= np.pi / 2:
            end += 1
        subset = np.cumsum(delta[start:end])
        increasing = subset - np.minimum.accumulate(subset)
        decreasing = subset - np.maximum.accumulate(subset)
        for excursion, extreme in ((increasing, np.argmin), (decreasing, np.argmax)):
            stop = int(np.argmax(np.abs(excursion)))
            if abs(excursion[stop]) > abs(best[0]):
                begin = int(extreme(subset[: stop + 1]))
                best = (float(excursion[stop]), start + begin, start + stop)
        start = end
    turns, first_frame, last_frame = best
    on_plane = axis @ normal
    return {
        "frames": len(wrist),
        "frame_dt_s": frame_dt,
        "duration_s": (len(wrist) - 1) * frame_dt,
        "fitted_palm_plane_normal": normal.tolist(),
        "median_tilt_from_plane_deg": float(
            np.rad2deg(np.median(np.arcsin(np.clip(np.abs(on_plane), 0, 1))))
        ),
        "usable_plane_fraction": float(valid.mean()),
        "signed_reference_turns": float(turns / (2 * np.pi)),
        "turn_interval_frames": [first_frame, last_frame],
        "source_sha256": sha256,
    }


def audit(upstream):
    package = upstream / "data/pen_spin"
    catalog = json.loads((package / "index.json").read_bytes())
    results = {}
    text = (upstream / "docs/RESULTS.md").read_text()
    scores = {
        clip: [int(a), int(na), int(b), int(nb)]
        for clip, a, na, b, nb in re.findall(
            r"\| (clip_\d+) \| (\d+)/(\d+) \| (\d+)/(\d+) \|", text
        )
    }
    for entry in catalog["clips"]:
        clip = entry["clip_id"]
        results[clip] = {
            **inspect_clip(
                package / entry["file"], entry["sha256"], catalog["frame_dt"]
            ),
            "published_simulation": dict(
                zip(
                    (
                        "nominal_successes",
                        "nominal_trials",
                        "disturbed_successes",
                        "disturbed_trials",
                    ),
                    scores[clip],
                    strict=True,
                )
            ),
        }
    if len(results) != catalog["clip_count"] or set(results) != set(scores):
        raise ValueError("The released clips and benchmark result table do not agree")
    return {
        "scope": "Local kinematic audit of Unitree reference trajectories and publisher-reported simulation results",
        "source": "https://github.com/unitreerobotics/unitree_dex5s_pen_spin/tree/3f11f6ecd60caf33df4acaa15f22f1a0933143ef",
        "clips": results,
        "published_totals": {
            key: sum(r["published_simulation"][key] for r in results.values())
            for key in next(iter(results.values()))["published_simulation"]
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = audit(args.upstream)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
