"""Compare contact-mode decisions on released DexJoCo2 tactile traces."""

import argparse
import hashlib
import json
from itertools import pairwise
from pathlib import Path
from statistics import median

import numpy as np
from dexjoco2_data import REPOSITORY, REVISION, TASKS
from pyarrow import parquet

SIDES = ("right", "left")
FORCE_THRESHOLD_N = 0.5
MIN_ACTIVE_PADS = 2
DWELL = 3
MATCH_TICKS = 6
MODES = ("threshold", "persistence", "freshness-aware")
CONDITIONS = ("recorded", "noise", "noise-and-outages")
COLUMNS = (
    "episode_index",
    "frame_index",
    "observation.finger_wrench.right",
    "observation.finger_wrench.left",
    "observation.contact_report_fresh",
    "observation.contact_sim_time",
    "observation.tactile_sim_time",
)


def evidence(force: np.ndarray, fresh: np.ndarray) -> np.ndarray:
    """Return a load state when every assignment of missing pads agrees."""
    lower = np.count_nonzero((force >= FORCE_THRESHOLD_N) & fresh, axis=1)
    upper = lower + np.count_nonzero(~fresh, axis=1)
    return np.where(
        lower >= MIN_ACTIVE_PADS, 1, np.where(upper < MIN_ACTIVE_PADS, 0, -1)
    )


def transitions(signal: np.ndarray, dwell: int, *, label_onset=False) -> np.ndarray:
    """Commit after a contiguous run of known evidence changes the load state."""
    edges = np.r_[0, np.flatnonzero(signal[1:] != signal[:-1]) + 1, len(signal)]
    starts, lengths = edges[:-1], np.diff(edges)
    valid = (lengths >= dwell) & (signal[starts] >= 0)
    starts = starts[valid]
    modes = signal[starts]
    changed = modes != np.r_[0, modes][:-1]
    delay = 0 if label_onset else dwell - 1
    return np.column_stack((starts[changed] + delay, modes[changed]))


def compare(
    reference: np.ndarray, prediction: np.ndarray
) -> tuple[int, int, list[int]]:
    """Pair same-direction switches at most six samples apart, once per event."""
    paired = set()
    delays = []
    ticks = prediction[:, 0]
    for tick, mode in reference:
        first = np.searchsorted(ticks, tick - MATCH_TICKS)
        last = np.searchsorted(ticks, tick + MATCH_TICKS, side="right")
        possible = [
            i
            for i in range(first, last)
            if i not in paired and prediction[i, 1] == mode
        ]
        if possible:
            closest = min(possible, key=lambda i: abs(ticks[i] - tick))
            paired.add(closest)
            delays.append(int(ticks[closest] - tick))
    return len(prediction) - len(paired), len(reference) - len(paired), delays


def faults(force: np.ndarray, fresh: np.ndarray, seed: np.random.SeedSequence):
    """Return each observation stream from the same trace without changing its labels."""
    rng = np.random.default_rng(seed)
    yield force, fresh
    noisy = np.maximum(0.0, force + rng.normal(0, 0.08, force.shape))
    tick = int(rng.integers(12, 45))
    while tick < len(force):
        pads = rng.choice(5, size=2, replace=False)
        noisy[tick, pads] += 0.8
        tick += int(rng.integers(45, 105))
    yield noisy, fresh
    missing, available = noisy.copy(), fresh.copy()
    tick = int(rng.integers(10, 55))
    while tick < len(force):
        length = int(rng.integers(4, 10))
        pads = rng.choice(5, size=int(rng.integers(2, 6)), replace=False)
        missing[tick : tick + length, pads] = 0.0
        available[tick : tick + length, pads] = False
        tick += int(rng.integers(42, 97))
    yield missing, available


def packed_arrays(table):
    channels = []
    for side in SIDES:
        packets = table[f"observation.finger_wrench.{side}"].combine_chunks()
        components = packets.values
        if not (
            np.all(np.diff(packets.offsets) == 5)
            and np.all(np.diff(components.offsets) == 6)
        ):
            raise ValueError(
                "Expected five fingertip wrenches with six components per hand"
            )
        force = components.values.to_numpy().reshape(-1, 5, 6)[..., :3]
        channels.append(np.linalg.norm(force, axis=-1))
    forces = np.stack(channels, axis=1)
    fresh = (
        table["observation.contact_report_fresh"]
        .combine_chunks()
        .values.to_numpy(zero_copy_only=False)
    )
    fresh = fresh.reshape(-1, 2, 5)
    time_error = np.abs(
        table["observation.contact_sim_time"].to_numpy()
        - table["observation.tactile_sim_time"].to_numpy()
    )
    if not np.isfinite(forces).all() or not np.isfinite(time_error).all():
        raise ValueError("The released wrench stream contains a nonfinite value")
    return forces, fresh, time_error


def summarize(rows: list[dict]) -> dict:
    summary = {}
    for condition in CONDITIONS:
        methods = {}
        for mode in MODES:
            group = [
                row
                for row in rows
                if row["condition"] == condition and row["mode"] == mode
            ]
            delays = [delay for row in group for delay in row["matched_delay_ticks"]]
            methods[mode] = {
                "frames": sum(row["frames"] for row in group),
                "reference_switches": sum(row["reference_switches"] for row in group),
                "false_switches": sum(row["false_switches"] for row in group),
                "missed_switches": sum(row["missed_switches"] for row in group),
                "uncertain_frames": sum(row["uncertain_frames"] for row in group),
                "median_delay_ticks": median(delays) if delays else None,
                "p95_absolute_delay_ticks": float(np.percentile(np.abs(delays), 95))
                if delays
                else None,
            }
        summary[condition] = methods
    return summary


def run(root: Path, output: Path) -> None:
    manifest = json.loads((root / "manifest.json").read_text())
    if (manifest["dataset"], manifest["revision"]) != (REPOSITORY, REVISION):
        raise ValueError("Use the pinned DexJoCo2 dataset from dexjoco2_data.py")
    files = {item["path"]: item for item in manifest["files"]}
    results, all_rows = {}, []
    for task in sorted(manifest["tasks"]):
        task_index = TASKS.index(task)
        target = root / task
        paths = sorted((target / "data").rglob("*.parquet")) + [
            target / "meta" / "info.json"
        ]
        for path in paths:
            expected = files[str(path.relative_to(root))]["sha256"]
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                    raise ValueError(f"Release checksum mismatch for {path}")
        table = parquet.read_table(paths[:-1], columns=list(COLUMNS))
        force, fresh, time_error = packed_arrays(table)
        ids, frames = table["episode_index"].to_numpy(), table["frame_index"].to_numpy()
        boundaries = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1, len(ids)]
        metadata = json.loads(paths[-1].read_text())
        episodes = ids[boundaries[:-1]]
        if (
            len(set(episodes)) != len(episodes)
            or metadata["fps"] != 30
            or len(force) != metadata["total_frames"]
            or len(episodes) != metadata["total_episodes"]
        ):
            raise ValueError(f"Release row counts or timing differ for {task}")
        rows = []
        for first, last in pairwise(boundaries):
            count = int(last - first)
            if not np.array_equal(frames[first:last], np.arange(count)):
                raise ValueError(
                    f"Incomplete frame sequence for {task} episode {ids[first]}"
                )
            for hand, side in enumerate(SIDES):
                loads = force[first:last, hand]
                available = fresh[first:last, hand]
                reference = transitions(
                    evidence(loads, available), DWELL, label_onset=True
                )
                settings = np.random.SeedSequence(
                    [20261231, task_index, int(ids[first]), hand]
                )
                for condition, (measured, mask) in zip(
                    CONDITIONS, faults(loads, available, settings), strict=True
                ):
                    apparent = (measured >= FORCE_THRESHOLD_N).sum(
                        axis=1
                    ) >= MIN_ACTIVE_PADS
                    guarded = evidence(measured, mask)
                    for mode, signal, dwell in zip(
                        MODES,
                        (apparent, apparent, guarded),
                        (1, DWELL, DWELL),
                        strict=True,
                    ):
                        extra, missed, delays = compare(
                            reference, transitions(signal, dwell)
                        )
                        rows.append(
                            {
                                "episode": int(ids[first]),
                                "hand": side,
                                "condition": condition,
                                "mode": mode,
                                "frames": count,
                                "reference_switches": len(reference),
                                "false_switches": extra,
                                "missed_switches": missed,
                                "uncertain_frames": int(np.count_nonzero(signal == -1)),
                                "matched_delay_ticks": delays,
                            }
                        )
        results[task] = {
            "episodes": len(episodes),
            "frames": len(frames),
            "recorded_nonfresh_pad_reports": int(np.count_nonzero(~fresh)),
            "maximum_source_tactile_contact_time_separation_s": float(time_error.max()),
            "groups": summarize(rows),
            "trials": rows,
        }
        all_rows.extend(rows)
        complete = results[task]["groups"]["noise-and-outages"]
        print(
            f"{task}: {len(episodes)} episodes, "
            f"false switches {complete['persistence']['false_switches']} → {complete['freshness-aware']['false_switches']}",
            flush=True,
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.with_suffix(".tmp")
    staging.write_text(
        json.dumps(
            {
                "scope": "offline tactile mode recognition with paired perturbations on recorded native DexJoCo2 traces",
                "dataset": REPOSITORY,
                "revision": REVISION,
                "hz": 30,
                "force_threshold_n": FORCE_THRESHOLD_N,
                "minimum_loaded_pads": MIN_ACTIVE_PADS,
                "dwell_ticks": DWELL,
                "matching_window_ticks": MATCH_TICKS,
                "groups": summarize(all_rows),
                "tasks": results,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    staging.replace(output)
    print(output, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.dataset, args.output)
