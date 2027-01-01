"""Load the released Minari episodes and verify their replay on the v2 scenes."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen

import h5py
import numpy as np

from .model import TASKS, make
from .validate import require_commissioning, write_report

DATASET_MANIFEST = Path(__file__).with_name("dataset_manifest.json")
STATE_PREFIX = "options/initial_state_dict/"


@dataclass(frozen=True)
class Demonstration:
    episode: int
    seed: int
    initial: dict[str, np.ndarray]
    observations: np.ndarray
    actions: np.ndarray
    success: np.ndarray


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch(tasks: tuple[str, ...], root: Path) -> None:
    manifest = json.loads(DATASET_MANIFEST.read_text())
    for entry in manifest["files"]:
        task = entry["task"]
        if task not in tasks:
            continue
        path = root / task / "human-v2" / entry["file"]
        if path.is_file() and file_sha256(path) == entry["sha256"]:
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        request = Request(entry["url"], headers={"User-Agent": "HL-Generalisation data acquisition"})
        with urlopen(request, timeout=45) as response:
            content = response.read(entry["bytes"] + 1)
        if len(content) != entry["bytes"] or hashlib.sha256(content).hexdigest() != entry["sha256"]:
            raise ValueError(f"Integrity mismatch while downloading {task}/{entry['file']}")
        with NamedTemporaryFile(dir=path.parent, delete=False) as staged:
            staging = Path(staged.name)
        try:
            staging.write_bytes(content)
            staging.replace(path)
        finally:
            staging.unlink(missing_ok=True)
        print(f"Verified {task}/{entry['file']}", flush=True)


def load(task: str, root: Path) -> tuple[dict, list[Demonstration]]:
    spec = TASKS[task]
    directory = root / task / "human-v2"
    manifest = json.loads(DATASET_MANIFEST.read_text())
    records = {row["file"]: row for row in manifest["files"] if row["task"] == task}
    for name, entry in records.items():
        if file_sha256(directory / name) != entry["sha256"]:
            raise ValueError(f"Expected the pinned release for {task}/{name}. Run hl adroit data")
    metadata = json.loads((directory / "metadata.json").read_text())
    expected = f"D4RL/{task}/human-v2"
    if (
        metadata.get("dataset_id") != expected
        or json.loads(metadata["env_spec"])["id"] != f"AdroitHand{spec.label}-v1"
    ):
        raise ValueError(f"Expected the original version 1 human collection for {task}")
    path = directory / "main_data.hdf5"
    episodes = []
    with h5py.File(path, "r") as data:
        for group in data.values():
            initial = {
                key.removeprefix(STATE_PREFIX): np.asarray(value, dtype=np.float64)
                for key, value in group.attrs.items()
                if key.startswith(STATE_PREFIX)
            }
            observations = np.asarray(group["observations"], dtype=np.float64)
            actions = np.asarray(group["actions"], dtype=np.float32)
            # Minari records reset info alongside the initial observation.
            success = np.asarray(group["infos/success"], dtype=bool)
            if (
                observations.shape != (len(actions) + 1, spec.observations)
                or actions.shape != (len(actions), spec.nu)
                or success.shape != (len(actions) + 1,)
                or not np.isfinite(observations).all()
                or not np.isfinite(actions).all()
                or np.max(abs(actions)) > 1.00001
                or initial.get("qpos", np.empty(0)).shape != (spec.nq,)
                or initial.get("qvel", np.empty(0)).shape != (spec.nq,)
            ):
                raise ValueError(f"Invalid demonstration data in {group.name}")
            episodes.append(
                Demonstration(
                    int(group.attrs["id"]),
                    int(group.attrs["seed"]),
                    initial,
                    observations,
                    actions,
                    success[1:],
                )
            )
    if (
        len(episodes) != metadata["total_episodes"]
        or sum(len(episode.actions) for episode in episodes) != metadata["total_steps"]
    ):
        raise ValueError(f"The demonstration file for {task} disagrees with its metadata")
    metadata["sha256"] = records[path.name]["sha256"]
    metadata["source"] = (
        f"https://huggingface.co/datasets/{manifest['dataset']}/tree/{manifest['revision']}/{task}/human-v2"
    )
    return metadata, sorted(episodes, key=lambda item: item.episode)


def success_metrics(success: np.ndarray) -> dict:
    longest = run = 0
    for value in success:
        run = run + 1 if value else 0
        longest = max(longest, run)
    return {
        "ever": bool(success.any()),
        "last": bool(success[-1]),
        "successful_ticks": int(success.sum()),
        "longest_success_streak": longest,
        "first_success_tick": int(np.argmax(success)) if success.any() else None,
    }


def replay(tasks: tuple[str, ...], root: Path, audit: Path, output: Path) -> dict:
    require_commissioning(audit)
    summary = {}
    for task in tasks:
        metadata, episodes = load(task, root)
        traces = []
        with make(task) as env:
            cap = env.spec.max_episode_steps
            for episode in episodes:
                observed, _ = env.reset(seed=episode.seed, options={"initial_state_dict": episode.initial})
                initial_delta = float(np.max(abs(observed - episode.observations[0])))
                errors = []
                outcomes = []
                for index, action in enumerate(episode.actions):
                    latest, _, _, _, info = env.unwrapped.step(action)
                    errors.append(float(np.mean(abs(latest - episode.observations[index + 1]))))
                    outcomes.append(info["success"])
                actual = np.array(outcomes, dtype=bool)
                traces.append(
                    {
                        "episode": episode.episode,
                        "source_ticks": len(actual),
                        "initial_observation_max_absolute_delta": initial_delta,
                        "first_20_observation_mae": float(np.mean(errors[:20])),
                        "recorded": success_metrics(episode.success),
                        "replayed_full": success_metrics(actual),
                        "replayed_within_native_horizon": success_metrics(actual[:cap]),
                    }
                )
        row = {
            "episode_count": len(traces),
            "max_initial_observation_delta": max(r["initial_observation_max_absolute_delta"] for r in traces),
            "median_first_20_observation_mae": median(r["first_20_observation_mae"] for r in traces),
            "episodes_with_20_successful_ticks": {
                key: sum(r[key]["successful_ticks"] >= 20 for r in traces)
                for key in ("recorded", "replayed_full", "replayed_within_native_horizon")
            },
            "dataset": metadata["dataset_id"],
            "sha256": metadata["sha256"],
            "source": metadata["source"],
            "environment": TASKS[task].env_id,
            "native_horizon": cap,
            "replays": traces,
        }
        summary[task] = row
        print(
            f"{task}: {len(traces)} demonstration replays, {row['episodes_with_20_successful_ticks']}",
            flush=True,
        )
    report = {
        "report_type": "restored-state demonstration replay",
        "commissioning_report": str(audit),
        "tasks": summary,
    }
    write_report(output, report)
    return report
