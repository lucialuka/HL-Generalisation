"""Replay and evaluate the released DexJoCo-X float64 demonstrations."""

import argparse
import fcntl
import hashlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from pathlib import Path

from dexjocox_data import publish
from dexjocox_portability import controller_math


def runtime_imports(upstream: Path, *, render=False) -> None:
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    if not render:
        os.environ.setdefault("MUJOCO_GL", "disable")
    if sys.platform == "darwin":
        os.environ.setdefault("PYOPENGL_PLATFORM", "darwin")
    sys.path[:0] = [str(upstream / part) for part in ("evaluation", "simulator", ".")]
    with controller_math():
        import audit_native_replay  # noqa: F401
        import runtime  # noqa: F401


def training_cells(bundle: Path, tasks=None, hands=None) -> dict:
    cells = {}
    for manifest in sorted((bundle / "manifests").glob("*.json")):
        if tasks and manifest.stem not in tasks:
            continue
        for row in json.loads(manifest.read_bytes()):
            if not hands or row["hand"] in hands:
                if row["split"] != "train":
                    raise ValueError("Expected only published training episodes")
                cells.setdefault((row["task"], row["hand"]), []).append(row)
    if (
        not cells
        or (tasks and set(tasks) != {task for task, _ in cells})
        or (hands and set(hands) != {hand for _, hand in cells})
    ):
        raise ValueError(
            "The requested DexJoCo-X training cells are missing from the local bundle"
        )
    return {
        key: sorted(rows, key=lambda row: row["scene_id"])
        for key, rows in cells.items()
    }


def spaced(rows: list[dict], count: int | None) -> list[dict]:
    if count is None or count >= len(rows):
        return rows
    return [rows[index * len(rows) // count] for index in range(count)]


def replay(job):
    from audit_native_replay import replay as reference_replay

    return reference_replay(job)


def report_json(path: Path, data: dict) -> None:
    publish(path, (json.dumps(data, indent=2, allow_nan=False) + "\n").encode())


@contextmanager
def episode_journal(output, resume, configuration):
    """Keep completed episodes across interruptions, with one writer per report."""
    journal = output.with_suffix(".episodes.jsonl")
    manifest = output.with_suffix(".run.json")
    signature = hashlib.sha256(
        json.dumps(configuration, sort_keys=True).encode()
    ).hexdigest()
    with journal.open("a+b" if resume else "x+b") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if output.exists():
            raise FileExistsError(output)
        if manifest.exists():
            if json.loads(manifest.read_bytes())["sha256"] != signature:
                raise ValueError(
                    f"Report settings differ from the journal at {journal}"
                )
        else:
            report_json(manifest, {"sha256": signature, "configuration": configuration})
        stream.seek(0)
        content = stream.read()
        end = content.rfind(b"\n") + 1
        results = [json.loads(line) for line in content[:end].splitlines()]
        if end != len(content):
            stream.truncate(end)

        def append(row):
            stream.write((json.dumps(row, allow_nan=False) + "\n").encode())
            stream.flush()

        yield results, append


def audit_identity(row):
    return tuple(
        row[key] for key in ("task", "hand", "scene_id", "seed", "tensor_sha256")
    )


def audit(
    upstream: Path,
    dataset: Path,
    output: Path,
    tasks,
    hands,
    count: int,
    workers: int,
    resume: bool,
) -> None:
    runtime_imports(upstream)
    from audit_native_replay import environment_fingerprint
    from reference_environment import reference_mismatches

    bundle = dataset / "bundle"
    source = json.loads((dataset / "provenance.json").read_bytes())
    cells = training_cells(bundle, tasks, hands)
    samples = [row for rows in cells.values() for row in spaced(rows, count)]
    fingerprint = environment_fingerprint()
    output.parent.mkdir(parents=True, exist_ok=True)
    keys = [audit_identity(row) for row in samples]
    configuration = {"source": source, "episodes": keys, "environment": fingerprint}
    with (
        episode_journal(output, resume, configuration) as (results, append),
        ProcessPoolExecutor(
            max_workers=workers, initializer=runtime_imports, initargs=(upstream,)
        ) as pool,
    ):
        seen = {audit_identity(row) for row in results}
        if len(seen) != len(results) or seen.difference(keys):
            raise ValueError(
                "Existing audit records do not match the requested episode roster"
            )
        jobs = [
            pool.submit(replay, (str(bundle), row, True))
            for row in samples
            if audit_identity(row) not in seen
        ]
        for job in as_completed(jobs):
            row = job.result()
            results.append(row)
            append(row)
            if len(results) % 7 == 0 or not row["passed"]:
                print(
                    f"{len(results)}/{len(samples)} {row['task']}/{row['hand']} {row['scene_id']} passed={row['passed']}",
                    flush=True,
                )
    results.sort(key=lambda row: (row["task"], row["hand"], row["scene_id"]))
    report = {
        "scope": "upstream native saved-action replay and full pre-action robot state comparison",
        "source": source,
        "cells": len(cells),
        "episodes": len(results),
        "physics_successes": sum(bool(row.get("task_success")) for row in results),
        "native_goals_observed": sum(
            row.get("first_success_step") is not None for row in results
        ),
        "early_terminations": sum(
            0 < row.get("executed_steps", 0) < row.get("saved_steps", 0)
            for row in results
        ),
        "verified_replays": sum(row["passed"] for row in results),
        "reference_environment_mismatches": reference_mismatches(fingerprint),
        "environment": fingerprint,
        "results": results,
    }
    report_json(output, report)
    print(
        f"Verified native replay and state on {report['verified_replays']}/{len(results)} episodes",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream", type=Path)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tasks", nargs="+")
    parser.add_argument("--hands", nargs="+")
    parser.add_argument("--per-cell", type=int, default=2)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.per_cell <= 50 or args.workers < 1:
        parser.error("Use 1–50 episodes per cell and at least one process")
    audit(
        args.upstream.resolve(),
        args.dataset,
        args.output,
        args.tasks,
        args.hands,
        args.per_cell,
        args.workers,
        args.resume,
    )
