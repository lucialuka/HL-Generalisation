"""Forecast VTDexManip glove contacts on held-out wearers and activities."""

import argparse
import hashlib
import json
import tarfile
from collections import Counter
from pathlib import Path

import numpy as np

MIRROR_REVISION = "ca68c6ba2166b10dc6470cc3cb87ab30b2664557"
PREPROCESS_REVISION = "595ed0f4ee238b83e61957423431a49fce0b7074"
SHA256 = {
    "info.tar.gz": "93e06bda8682eefa511f72fc3ff885b4cb1e7889fc5fa370291541266f86bb54",
    "tactile.tar.gz": "3eaf7a2a8e9470a476bbb7c762c131bc9d333fab7197898170ede152923c9db9",
}
CONTACT_THRESHOLD = 0.2
HISTORY = 8
HORIZON = 8
CHANNELS = 20
RIDGE = 0.006
OUTAGE_LENGTH = 6
OUTAGE_RATE = 0.016
SCENARIOS = ("recorded", "outage")
METHODS = ("persistence", "raw_trend", "pooled_ridge", "contact_conditioned_ridge")


def json_members(path, directory):
    with tarfile.open(path, "r|gz") as bundle:
        for entry in bundle:
            name = Path(entry.name)
            if (
                entry.isfile()
                and name.parent == Path(directory)
                and name.suffix == ".json"
            ):
                yield name.stem, json.load(bundle.extractfile(entry))


def load(data):
    for name, expected in SHA256.items():
        with (data / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"The delivered {name} does not match the pinned data")
    labels = {}
    activity_names = {}
    for file, group in json_members(data / "info.tar.gz", "info"):
        group_id = int(file.removesuffix("_labels"))
        for example in group:
            identifier, activity = int(example["id"]), int(example["class_id"])
            if identifier // 1000 != group_id or identifier in labels:
                raise ValueError("Unexpected or duplicate tactile labels")
            labels[identifier] = (group_id // 100 - 1, activity)
            if (
                activity_names.setdefault(activity, example["class"])
                != example["class"]
            ):
                raise ValueError("An activity ID has multiple labels")
    recordings = {}
    for name, frames in json_members(data / "tactile.tar.gz", "tactile"):
        identifier = int(name)
        values = np.asarray(frames, dtype=np.float64)
        if (
            identifier in recordings
            or values.ndim != 3
            or values.shape[1:] != (4, 5)
            or not np.isfinite(values).all()
            or len(values) <= HISTORY + HORIZON
        ):
            raise ValueError(f"Invalid tactile sequence {name}")
        recordings[identifier] = values.reshape(-1, CHANNELS)
    if recordings.keys() != labels.keys():
        raise ValueError(
            "The archive's labels and tactile recordings have different IDs"
        )
    return [
        (key, *labels[key], recordings[key]) for key in sorted(labels)
    ], activity_names


def blackout(raw, identifier):
    rng = np.random.default_rng(51031 + identifier)
    start = rng.random(raw.shape) < OUTAGE_RATE
    start[0] = False
    clock = np.arange(len(raw))[:, None]
    last_onset = np.maximum.accumulate(np.where(start, clock, -OUTAGE_LENGTH), axis=0)
    missing = clock - last_onset < OUTAGE_LENGTH
    last_valid = np.maximum.accumulate(np.where(missing, 0, clock), axis=0)
    values = raw[last_valid, np.arange(CHANNELS)]
    return values, clock - last_valid


def example(raw, identifier, scenario):
    if scenario == "recorded":
        observed, age = raw, np.zeros_like(raw)
    else:
        observed, age = blackout(raw, identifier)
    ticks = np.arange(HISTORY, len(raw) - HORIZON)
    current = observed[ticks]
    observed_mode = current > CONTACT_THRESHOLD
    true_mode = raw[ticks] > CONTACT_THRESHOLD
    occupancy = (observed_mode.sum(axis=1, keepdims=True) - observed_mode) / (
        CHANNELS - 1
    )
    features = np.stack(
        (
            np.ones_like(current),
            (current - CONTACT_THRESHOLD) / CONTACT_THRESHOLD,
            (current - observed[ticks - 1]) / CONTACT_THRESHOLD,
            (current - observed[ticks - 4]) / CONTACT_THRESHOLD,
            (current - observed[ticks - HISTORY]) / CONTACT_THRESHOLD,
            occupancy,
            age[ticks] / OUTAGE_LENGTH,
        ),
        axis=2,
    )
    future = raw[ticks + HORIZON] > CONTACT_THRESHOLD
    slope = (current - observed[ticks - 4]) / 4
    return (
        features,
        observed_mode,
        true_mode,
        future,
        current + HORIZON * slope > CONTACT_THRESHOLD,
    )


def stats(features, state, target):
    conditioned = np.stack((np.ones_like(state), ~state, state), axis=2)
    weight = conditioned.astype(np.float64)
    gram = np.einsum("tcm,tci,tcj->mcij", weight, features, features)
    signed_target = 2.0 * target - 1.0
    rhs = np.einsum("tcm,tci,tc->mci", weight, features, signed_target)
    return gram, rhs


def fit(rows, subjects, activities, scenario):
    gram, rhs = {}, {}
    for identifier, subject, activity, raw in rows:
        features, mode, _, target, _ = example(raw, identifier, scenario)
        local_gram, local_rhs = stats(features, mode, target)
        pair = subject, activity
        if pair not in gram:
            gram[pair], rhs[pair] = local_gram, local_rhs
        else:
            gram[pair] += local_gram
            rhs[pair] += local_rhs
    models = {}
    for subject in subjects:
        for activity in activities:
            training = [key for key in gram if key[0] != subject and key[1] != activity]
            matrix = np.sum([gram[key] for key in training], axis=0)
            vector = np.sum([rhs[key] for key in training], axis=0)
            counts = matrix[..., 0, 0].copy()
            shrinkage = np.diag([0.0, *([RIDGE] * (matrix.shape[-1] - 1))])
            floor = 1e-9 * np.eye(matrix.shape[-1])
            coefficients = np.linalg.solve(
                matrix + counts[..., None, None] * shrinkage + floor,
                vector[..., None],
            )[..., 0]
            coefficients[1:] = np.where(
                counts[1:, :, None] > 0, coefficients[1:], coefficients[:1]
            )
            models[subject, activity] = coefficients
    return models


def counts(prediction, true_mode, future):
    actual_change = true_mode != future
    guessed_change = prediction != true_mode
    onset = ~true_mode & future
    release = true_mode & ~future
    return Counter(
        tp=int(np.count_nonzero(prediction & future)),
        fp=int(np.count_nonzero(prediction & ~future)),
        tn=int(np.count_nonzero(~prediction & ~future)),
        fn=int(np.count_nonzero(~prediction & future)),
        anticipated_onsets=int(np.count_nonzero(onset & prediction)),
        anticipated_releases=int(np.count_nonzero(release & ~prediction)),
        onsets=int(np.count_nonzero(onset)),
        releases=int(np.count_nonzero(release)),
        stable=int(np.count_nonzero(~actual_change)),
        false_changes=int(np.count_nonzero(~actual_change & guessed_change)),
    )


def summarize(stat):
    def fraction(a, b):
        return a / b if b else None

    tp, fp, tn, fn = (stat[k] for k in ("tp", "fp", "tn", "fn"))
    return {
        **stat,
        "contact_f1": fraction(2 * tp, 2 * tp + fp + fn),
        "balanced_accuracy": (tp / (tp + fn) + tn / (tn + fp)) / 2
        if tp + fn and tn + fp
        else None,
        "onset_recall": fraction(stat["anticipated_onsets"], stat["onsets"]),
        "release_recall": fraction(stat["anticipated_releases"], stat["releases"]),
        "false_change_rate": fraction(stat["false_changes"], stat["stable"]),
    }


def evaluate(rows, activity_names, scenario):
    subjects = sorted({row[1] for row in rows})
    models = fit(rows, subjects, sorted(activity_names), scenario)
    by_recording = []
    totals = {method: Counter() for method in METHODS}
    for identifier, subject, activity, raw in rows:
        features, observed, current, future, trend = example(raw, identifier, scenario)
        coefficient = models[subject, activity]
        pooled = np.einsum("tci,ci->tc", features, coefficient[0]) > 0
        regime_scores = np.einsum("tci,mci->mtc", features, coefficient[1:])
        conditioned = np.where(observed, regime_scores[1], regime_scores[0]) > 0
        scores = {}
        for name, prediction in zip(
            METHODS, (observed, trend, pooled, conditioned), strict=True
        ):
            stat = counts(prediction, current, future)
            totals[name].update(stat)
            scores[name] = stat
        by_recording.append(
            {
                "id": identifier,
                "subject_group": subject + 1,
                "activity": activity,
                "scores": scores,
            }
        )
    return {
        "totals": {k: summarize(v) for k, v in totals.items()},
        "recordings": by_recording,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh report path")
    rows, activity_names = load(args.data)
    report = {
        "scope": "Recorded human tactile forecast using the released binary contact threshold",
        "release": MIRROR_REVISION,
        "upstream_preprocessing": PREPROCESS_REVISION,
        "archive_sha256": SHA256,
        "contact_threshold": CONTACT_THRESHOLD,
        "observed_history_gap_frames": HISTORY,
        "forecast_frames": HORIZON,
        "channels": CHANNELS,
        "ridge": RIDGE,
        "subjects": len({r[1] for r in rows}),
        "activities": activity_names,
        "recordings": len(rows),
        "frames": sum(len(row[3]) for row in rows),
        "synthetic_outage_frames": OUTAGE_LENGTH,
        "synthetic_outage_start_probability": OUTAGE_RATE,
        "cross_validation": "Exclude the query's subject and activity from fitting every model",
        "scenarios": {},
    }
    for name in SCENARIOS:
        scored = evaluate(rows, activity_names, name)
        report["scenarios"][name] = scored
        for method, metrics in scored["totals"].items():
            print(
                name,
                method,
                {
                    k: round(metrics[k], 4)
                    for k in (
                        "contact_f1",
                        "onset_recall",
                        "release_recall",
                        "false_change_rate",
                    )
                },
                flush=True,
            )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
