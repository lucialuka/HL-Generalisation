"""Test atomic-skill retrieval on held-out recorded LabDex compositions."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from statistics import median
from urllib.request import urlopen

import numpy as np
from dexjoco2_data import fetch_file
from pyarrow import parquet
from scipy.spatial import cKDTree

REPOSITORY = "serandt/LabDex"
REVISION = "6e7a426890b29e9653aba2acaaea936907670e4d"
TASKS = (
    "atomic/place_the_round_bottom_flask_on_the_heater",
    "atomic/turn_on_the_heater",
    "compositional/place_the_round_bottom_flask_on_the_heater_and_turn_it_on",
)
LOOKAHEAD = 5
NEIGHBORS = 8
MODES = (
    "hold",
    "velocity",
    "fitted-velocity",
    "flat",
    "flat-relative",
    "phase",
    "phase-relative",
)


def publish(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_suffix(".tmp")
    staging.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    staging.replace(path)


def listing(hub: str, prefix: str) -> dict:
    url = f"{hub}/api/datasets/{REPOSITORY}/tree/{REVISION}/{prefix}?recursive=true"
    with urlopen(url, timeout=30) as response:
        items = json.load(response)
    return {
        item["path"]: item
        for item in items
        if item["type"] == "file"
        and item["path"].startswith(prefix + "/")
        and ".." not in PurePosixPath(item["path"]).parts
    }


def fetch(root: Path, hub: str, count: int, *, fresh_test=False) -> None:
    def download(file):
        return fetch_file(hub, root, file, repository=REPOSITORY, revision=REVISION)

    releases = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for task in TASKS:
            prefix = f"data/{task}"
            meta = listing(hub, f"{prefix}/meta")
            info = download(meta[f"{prefix}/meta/info.json"])
            labels = download(meta[f"{prefix}/meta/episodes.jsonl"])
            metadata = json.loads((root / info["path"]).read_bytes())
            rows = [
                json.loads(line)
                for line in (root / labels["path"]).read_text().splitlines()
            ]
            episodes = [
                row
                for row in rows
                if task.startswith("compositional/") or row["episode_index"] % 5 != 4
            ]
            ids = np.linspace(
                0, len(episodes) - 1, min(count, len(episodes)), dtype=int
            )
            if fresh_test and task == TASKS[-1]:
                primary = json.loads((root / "manifest.json").read_bytes())
                earlier = {
                    int(Path(file["path"]).stem.removeprefix("episode_"))
                    for file in primary["tasks"][task]["episodes"]
                }
                episodes = [
                    row for row in episodes if row["episode_index"] not in earlier
                ]
                if len(episodes) < count:
                    raise ValueError(
                        "Too few disjoint compositional episodes for a second cohort"
                    )
                ids = np.linspace(0, len(episodes) - 1, count, dtype=int)
            available = listing(hub, f"{prefix}/data")
            inputs = []
            for index in ids:
                episode = episodes[index]["episode_index"]
                path = metadata["data_path"].format(
                    episode_chunk=episode // metadata["chunks_size"],
                    episode_index=episode,
                )
                inputs.append(available[f"{prefix}/{path}"])
            releases[task] = {
                "info": info,
                "labels": labels,
                "episodes": list(pool.map(download, inputs)),
            }
            print(f"{task}: {len(inputs)} verified episode files", flush=True)
    publish(
        root / ("manifest-fresh.json" if fresh_test else "manifest.json"),
        {"dataset": REPOSITORY, "revision": REVISION, "tasks": releases},
    )


@dataclass(frozen=True)
class Trace:
    episode: int
    observed: np.ndarray
    action: np.ndarray
    features: np.ndarray


def checked(root: Path, record: dict) -> Path:
    target = root / record["path"]
    with target.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != record["sha256"]:
        raise ValueError(f"Release checksum mismatch for {target}")
    return target


def load(root: Path, release: dict) -> list[Trace]:
    info = json.loads(checked(root, release["info"]).read_bytes())
    labels = {
        row["episode_index"]: row["length"]
        for row in map(
            json.loads, checked(root, release["labels"]).read_text().splitlines()
        )
    }
    state = info["features"]["observation.state"]["names"]
    command = info["features"]["action"]["names"]
    position = [state.index(name) for name in command]
    auxiliary = [
        i for i, name in enumerate(state) if name.endswith((".vel", ".torque"))
    ]
    if info["fps"] != 20 or len(position) != 19:
        raise ValueError("Expected the released 20 Hz Franka–XHand action schema")
    result = []
    for file in release["episodes"]:
        table = parquet.read_table(
            checked(root, file),
            columns=["action", "observation.state", "episode_index", "frame_index"],
        )
        state_array, action = (
            np.asarray(table[key].to_pylist(), dtype=float)
            for key in ("observation.state", "action")
        )
        episodes = table["episode_index"].to_numpy()
        episode = int(episodes[0])
        if (
            not np.all(episodes == episode)
            or len(episodes) != labels[episode]
            or len(episodes) <= LOOKAHEAD
            or not np.array_equal(
                table["frame_index"].to_numpy(), np.arange(len(episodes))
            )
            or not np.isfinite(state_array).all()
            or not np.isfinite(action).all()
        ):
            raise ValueError(
                f"Invalid recorded state-action trace for episode {episode}"
            )
        result.append(
            Trace(
                episode,
                state_array[:, position],
                action,
                state_array[:, position + auxiliary],
            )
        )
    return result


def fingerprints(action: np.ndarray):
    packed = action.astype("<f4", copy=False)
    for start in range(len(packed) - 9):
        window = packed[start : start + 10]
        if np.ptp(window, axis=0).max() > 0.01:
            yield start, hashlib.blake2b(window.tobytes(), digest_size=16).digest()


def index_windows(traces: list[Trace]) -> dict:
    index = {}
    for trace in traces:
        for tick, key in fingerprints(trace.action):
            index.setdefault(key, []).append((trace, tick))
    return index


def overlap(trace: Trace, index: dict) -> dict | None:
    best = None
    for start, key in fingerprints(trace.action):
        for test, offset in index.get(key, ()):
            maximum = min(len(trace.action) - start, len(test.action) - offset)
            if best is not None and best["shared_frames"] >= maximum:
                continue
            different = np.flatnonzero(
                np.any(
                    trace.action[start : start + maximum]
                    != test.action[offset : offset + maximum],
                    axis=1,
                )
            )
            length = int(different[0]) if len(different) else maximum
            if best is None or length > best["shared_frames"]:
                best = {
                    "source_episode": trace.episode,
                    "test_episode": test.episode,
                    "source_start_frame": start,
                    "test_start_frame": offset,
                    "shared_frames": length,
                    "source_frames": len(trace.action),
                }
    return best


def velocity(trace: Trace) -> np.ndarray:
    ticks = np.arange(len(trace.observed))
    earlier = np.maximum(ticks - 4, 0)
    elapsed = np.maximum(ticks - earlier, 1)
    return (trace.observed - trace.observed[earlier]) / elapsed[:, None]


def fit_lead(traces: list[Trace]) -> np.ndarray:
    speeds = np.concatenate([velocity(trace)[:-LOOKAHEAD] for trace in traces])
    displacement = np.concatenate(
        [trace.action[LOOKAHEAD:] - trace.observed[:-LOOKAHEAD] for trace in traces]
    )
    coefficient = (speeds * displacement).sum(axis=0) / (0.02 + (speeds**2).sum(axis=0))
    return np.clip(coefficient, 0.0, 2.0 * LOOKAHEAD)


class Bank:
    def __init__(self, traces: list[Trace], scale: np.ndarray):
        self.tree = cKDTree(
            np.concatenate([trace.features[:-LOOKAHEAD] / scale for trace in traces])
        )
        self.observed = np.concatenate(
            [trace.observed[:-LOOKAHEAD] for trace in traces]
        )
        self.future = np.concatenate([trace.action[LOOKAHEAD:] for trace in traces])
        self.progress = np.concatenate(
            [np.linspace(0, 1, len(trace.action))[:-LOOKAHEAD] for trace in traces]
        )

    def proposals(self, inputs: np.ndarray, current: np.ndarray):
        distances, ids = self.tree.query(inputs, k=NEIGHBORS)
        weight = 1.0 / (0.05 + distances)
        weight /= weight.sum(axis=1, keepdims=True)
        absolute = np.einsum("tn,tnj->tj", weight, self.future[ids])
        correction = np.einsum(
            "tn,tnj->tj", weight, current[:, None] - self.observed[ids]
        )
        progress = np.einsum("tn,tn->t", weight, self.progress[ids])
        return (
            absolute,
            absolute + np.clip(correction, -0.15, 0.15),
            progress,
            distances[:, 0],
        )


def predict(
    trace: Trace, banks: list[Bank], scale: np.ndarray, lead: np.ndarray
) -> tuple[dict, int | None]:
    position = trace.observed[:-LOOKAHEAD]
    inputs = trace.features[:-LOOKAHEAD] / scale
    flat, place, turn = [bank.proposals(inputs, position) for bank in banks]
    ready = (place[2] >= 0.82) & (turn[3] <= place[3] + 0.4)
    transitions = np.flatnonzero(ready[:-2] & ready[1:-1] & ready[2:]) + 2
    boundary = int(transitions[0]) if len(transitions) else None
    second = np.arange(len(inputs)) >= (
        boundary if boundary is not None else len(inputs)
    )
    speed = velocity(trace)[:-LOOKAHEAD]
    return {
        "hold": position,
        "velocity": position + np.clip(speed * LOOKAHEAD, -0.15, 0.15),
        "fitted-velocity": position + np.clip(speed * lead, -0.15, 0.15),
        "flat": flat[0],
        "flat-relative": flat[1],
        "phase": np.where(second[:, None], turn[0], place[0]),
        "phase-relative": np.where(second[:, None], turn[1], place[1]),
    }, boundary


def score(root: Path, output: Path, *, fresh_test=False) -> None:
    manifest_name = "manifest-fresh.json" if fresh_test else "manifest.json"
    manifest = json.loads((root / manifest_name).read_bytes())
    if (manifest["dataset"], manifest["revision"]) != (REPOSITORY, REVISION):
        raise ValueError("Use the pinned LabDex release")
    place, turn, tests = [load(root, manifest["tasks"][name]) for name in TASKS]
    if fresh_test:
        primary = json.loads((root / "manifest.json").read_bytes())
        earlier = load(root, primary["tasks"][TASKS[-1]])
        earlier_windows = index_windows(earlier)
        if {trace.episode for trace in earlier} & {
            trace.episode for trace in tests
        } or any(overlap(trace, earlier_windows) is not None for trace in tests):
            raise ValueError(
                "The fresh composition cohort repeats data from the first cohort"
            )
    test_windows = index_windows(tests)
    source, overlaps = [[], []], {}
    for name, group, retained in zip(TASKS[:2], (place, turn), source, strict=True):
        overlaps[name] = []
        for trace in group:
            shared = overlap(trace, test_windows)
            if shared is None:
                retained.append(trace)
            else:
                overlaps[name].append(shared)
    if any(len(group) < 2 for group in source):
        raise ValueError(
            "Too few independent source episodes after excluding shared action windows"
        )
    scales = np.maximum(
        np.concatenate([trace.features for group in source for trace in group]).std(
            axis=0
        ),
        0.05,
    )
    banks = [Bank(group, scales) for group in (source[0] + source[1], *source)]
    lead = fit_lead(source[0] + source[1])
    rows = []
    for trace in tests:
        predicted, boundary = predict(trace, banks, scales, lead)
        target = trace.action[LOOKAHEAD:]
        results = {}
        for mode in MODES:
            difference = abs(predicted[mode] - target)
            results[mode] = {
                "arm_mae_rad": float(difference[:, :7].mean()),
                "finger_mae_rad": float(difference[:, 7:].mean()),
            }
        rows.append(
            {
                "episode": trace.episode,
                "frames": len(target),
                "switch_tick": boundary,
                "metrics": results,
            }
        )
    summary = {
        mode: {
            measure: median(row["metrics"][mode][measure] for row in rows)
            for measure in ("arm_mae_rad", "finger_mae_rad")
        }
        for mode in MODES
    }
    publish(
        output,
        {
            "scope": "250 ms action prediction on held-out LabDex compositional trajectories with measured state at each query",
            "upstream_revision": REVISION,
            "tasks": TASKS,
            "neighbors": NEIGHBORS,
            "lookahead_ticks": LOOKAHEAD,
            "fresh_test": fresh_test,
            "fitted_lead_ticks": lead.tolist(),
            "source_episodes": dict(zip(TASKS[:2], map(len, source), strict=True)),
            "excluded_shared_episodes": [
                len(place) - len(source[0]),
                len(turn) - len(source[1]),
            ],
            "shared_action_windows": overlaps,
            "test_episodes": len(tests),
            "groups": summary,
            "trials": rows,
        },
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    download = commands.add_parser("fetch")
    download.add_argument("root", type=Path)
    download.add_argument("--hub", default="https://huggingface.co")
    download.add_argument("--count", type=int, default=48)
    download.add_argument("--fresh-test", action="store_true")
    evaluate = commands.add_parser("score")
    evaluate.add_argument("root", type=Path)
    evaluate.add_argument("output", type=Path)
    evaluate.add_argument("--fresh-test", action="store_true")
    args = parser.parse_args()
    if args.command == "fetch":
        if args.count < 2:
            parser.error("Select at least two episodes for each task")
        fetch(args.root, args.hub.rstrip("/"), args.count, fresh_test=args.fresh_test)
    else:
        score(args.root, args.output, fresh_test=args.fresh_test)
