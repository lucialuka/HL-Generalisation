"""Check physical transition records and clock cadence in a released HandsOn shard."""

import argparse
import hashlib
import json
import shutil
import tarfile
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import numpy as np
import zarr

ROBOT_FIELDS = (
    "robot_joint_position",
    "robot_joint_velocity",
    "tcp_state",
)
TASK_FIELDS = (
    "task_rigid_body_state",
    "task_articulation_root_state",
    "task_articulation_dof_position",
    "task_articulation_dof_velocity",
)


def array(data, schema, name, steps):
    value = data[name][:]
    spec = schema[name]
    if (
        value.shape != (steps, *spec["shape_per_step"])
        or value.dtype != np.dtype(spec["dtype"])
        or not np.isfinite(value).all()
    ):
        raise ValueError(
            f"{name} does not satisfy the released shape, dtype and finite-value contract"
        )
    return value


def measure(data, schema, meta):
    steps, fps = int(meta["step_count"]), float(meta["data_fps"])
    if steps < 2 or not np.isfinite(fps) or fps <= 0:
        raise ValueError(
            "An episode needs consecutive timing observations and a positive sample rate"
        )

    def read(name):
        return array(data, schema, name, steps)

    start = read("newton_sim_time").ravel()
    end = read("next_newton_sim_time").ravel()
    sim_dt = end - start
    wall_dt = np.diff(read("wall_timestamp"))
    if (sim_dt <= 0).any() or (wall_dt <= 0).any():
        raise ValueError("Control and wall-clock time must advance")
    frequency = len(wall_dt) / wall_dt.sum()
    cadence = meta["wall_clock_sampling"]
    if not np.isclose(frequency, cadence["mean_hz"], rtol=0, atol=1e-6):
        raise ValueError("Measured wall frequency differs from the collector summary")

    counts = read("next_newton_substep_count").ravel()
    substep_time = read("next_newton_substep_sim_time").squeeze(-1)
    if (counts < 1).any() or (counts > substep_time.shape[1]).any():
        raise ValueError("Invalid per-transition physics substep count")
    scheduled = np.arange(substep_time.shape[1]) < counts[:, None]
    targets = read("next_newton_substep_robot_joint_target")
    target_mask = read("next_newton_substep_robot_joint_target_valid")
    if (
        targets.shape != target_mask.shape
        or not (target_mask[scheduled] != 0).any(axis=(1, 2)).all()
    ):
        raise ValueError("A recorded physics substep is missing its joint target")
    row = np.arange(steps)
    seams = {}
    final_samples = {}
    task_fields = tuple(field for field in TASK_FIELDS if f"newton_{field}" in schema)
    if not task_fields:
        raise ValueError("The recording does not declare any physical object state")
    for field in ROBOT_FIELDS + task_fields:
        before = read(f"newton_{field}")
        after = read(f"next_newton_{field}")
        substep = read(f"next_newton_substep_{field}")
        seams[field] = float(np.max(np.abs(after[:-1] - before[1:])))
        final_samples[field] = float(np.max(np.abs(substep[row, counts - 1] - after)))

    success = np.flatnonzero(read("succeed"))
    terminal = np.flatnonzero(read("terminal"))
    return {
        "recording_generation": meta["dataset_generation"],
        "steps": steps,
        "physics_substeps": int(counts.sum()),
        "distinct_substep_counts": np.unique(counts).tolist(),
        "data_fps": fps,
        "max_sim_period_error_s": float(np.max(np.abs(sim_dt - 1 / fps))),
        "max_sim_clock_seam_error_s": float(np.max(np.abs(end[:-1] - start[1:]))),
        "max_timestamp_label_error_s": float(
            max(
                np.max(np.abs(read("timestamp") - start)),
                np.max(np.abs(read("next_timestamp") - end)),
            )
        ),
        "max_substep_tag_offset_from_control_start_s": float(
            np.max(np.abs(substep_time - start[:, None])[scheduled])
        ),
        "max_state_seam_abs_error": seams,
        "max_final_substep_abs_error": final_samples,
        "success_at_last_tick": success.tolist() == [steps - 1],
        "terminal_at_last_tick": terminal.tolist() == [steps - 1],
        "wall_mean_hz": float(frequency),
        "wall_interval_p95_ms": float(np.percentile(wall_dt, 95) * 1000),
        "wall_intervals": len(wall_dt),
        "wall_intervals_over_nominal": int((wall_dt > 1 / fps + 1e-9).sum()),
        "collector_cadence_qualified": bool(cadence["qualified"]),
    }


def inspect(archive, manifest):
    inventory = json.loads(manifest.read_bytes())["shards"]
    source = next(row for row in inventory if Path(row["path"]).name == archive.name)
    with archive.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if archive.stat().st_size != source["bytes"] or digest != source["sha256"]:
        raise ValueError("The downloaded shard does not match its release manifest")

    results = []
    sessions = set()
    with tarfile.open(archive, mode="r:") as bundle, TemporaryDirectory() as directory:
        names = [
            member.name
            for member in bundle.getmembers()
            if member.isfile() and member.name.endswith("/replay.zarr.zip")
        ]
        episodes = {Path(name).parent.name for name in names}
        if episodes != set(source["episodes"]) or len(names) != source["episode_count"]:
            raise ValueError(
                "The archive does not contain the manifest's episode roster"
            )
        recording = Path(directory) / "episode.zip"
        for name in names:
            parent = Path(name).parent
            meta = json.load(bundle.extractfile(str(parent / "collection_meta.json")))
            schema = json.load(
                bundle.extractfile(str(parent / "recording_schema.json"))
            )
            if meta["episode_id"] != parent.name or meta["task_outcome"] != "success":
                raise ValueError(
                    f"Collector identity or outcome differs for {parent.name}"
                )
            sessions.add(meta["collection_session_id"])
            with bundle.extractfile(name) as src, recording.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            with zarr.ZipStore(str(recording), mode="r") as store:
                root_path = "replay.zarr" if "replay.zarr/.zgroup" in store else ""
                root = zarr.open_group(store=store, path=root_path, mode="r")
                results.append(
                    {
                        "episode": parent.name,
                        **measure(root["data"], schema["fields"], meta),
                    }
                )
    return {
        "scope": "Offline audit of released Newton/Wuji2 transition arrays and collector clocks",
        "shard": source["path"],
        "shard_sha256": digest,
        "shards_manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "task_id": source["task_id"],
        "episodes": len(results),
        "collection_sessions": len(sessions),
        "steps": sum(row["steps"] for row in results),
        "physics_substeps": sum(row["physics_substeps"] for row in results),
        "exact_physical_state_boundaries": sum(
            not (
                any(row["max_state_seam_abs_error"].values())
                or any(row["max_final_substep_abs_error"].values())
            )
            for row in results
        ),
        "last_tick_success_and_terminal": sum(
            row["success_at_last_tick"] and row["terminal_at_last_tick"]
            for row in results
        ),
        "collector_cadence_qualified": sum(
            row["collector_cadence_qualified"] for row in results
        ),
        "episode_wall_hz_median": median(row["wall_mean_hz"] for row in results),
        "wall_intervals": sum(row["wall_intervals"] for row in results),
        "wall_intervals_over_nominal": sum(
            row["wall_intervals_over_nominal"] for row in results
        ),
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shard", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = inspect(args.shard, args.manifest)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(
        f"Audited {report['episodes']} episodes, {report['steps']} transitions and {report['physics_substeps']} recorded substeps"
    )


if __name__ == "__main__":
    main()
