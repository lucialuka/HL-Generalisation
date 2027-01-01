"""Paired seed evaluation, scaling and reusable summary statistics."""

import json
import platform
from collections.abc import Iterable
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from .experiment import simulate
from .memory import Archive, Experience
from .model import DT, Structure
from .plant import EPISODE_STEPS, SCENARIOS, Scenario

TRAIN_SEEDS = range(101, 111)
TEST_SEEDS = range(1001, 1021)
AGENT_SEEDS = range(301, 307)
TEST_MODES = ("fixed", "parameter", "switch", "episode", "composed", "oracle")


def fit_trial(scenario: Scenario, seed: int, **kwargs) -> Experience | None:
    return simulate(scenario, "fixed", seed, collect=True, phase="training", **kwargs).experience


def train(seeds: Iterable[int] = TRAIN_SEEDS, progress=print) -> Archive:
    examples = []
    for scenario in SCENARIOS.values():
        if scenario.split != "development" or scenario.change not in ("none", "shift"):
            continue
        for seed in seeds:
            item = fit_trial(scenario, seed)
            if item is not None:
                examples.append(item)
        progress(f"Collected {scenario.name}")
    return Archive.compact(examples)


def compare(
    scenarios: Iterable[Scenario],
    modes: Iterable[str],
    seeds: Iterable[int],
    archive: Archive,
    extra: tuple[Structure, ...] = (),
    progress=print,
) -> list[dict]:
    rows = []
    for scenario in scenarios:
        for mode in modes:
            for seed in seeds:
                rows.append(simulate(scenario, mode, seed, archive, extra=extra).metrics)
        progress(f"Finished {scenario.name}")
    return rows


def interval(changes: np.ndarray) -> tuple[float, float] | None:
    if len(changes) < 2:
        return None
    generator = np.random.default_rng(7451)
    indices = generator.integers(0, len(changes), size=(4000, len(changes)))
    low, high = np.quantile(changes[indices].mean(axis=1), (0.025, 0.975))
    return float(low), float(high)


def binomial_interval(successes: int, n: int) -> tuple[float, float]:
    p, z = successes / n, 1.96
    denominator = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denominator
    radius = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denominator
    return max(0.0, center - radius), min(1.0, center + radius)


def summarize(rows: list[dict]) -> list[dict]:
    grouped = {}
    for row in rows:
        grouped.setdefault((row["scenario"], row["mode"]), []).append(row)
    summaries = []
    for (scenario, mode), trials in grouped.items():
        fixed = {row["seed"]: row for row in grouped.get((scenario, "fixed"), [])}
        changes = np.asarray(
            [row["post_mae"] - fixed[row["seed"]]["post_mae"] for row in trials if row["seed"] in fixed]
        )
        detection = [row["detection_s"] for row in trials if row["detection_s"] is not None]
        recovery = [row["recovery_s"] for row in trials if row["recovery_s"] is not None]
        successes = np.asarray([row["one_shot"] for row in trials], dtype=float)
        summaries.append(
            {
                "scenario": scenario,
                "mode": mode,
                "n": len(trials),
                "phase": trials[0]["phase"],
                "post_mae": float(np.mean([row["post_mae"] for row in trials])),
                "paired_delta": float(np.mean(changes)) if len(changes) else None,
                "paired_ci95": interval(changes),
                "detection_s": float(np.median(detection)) if detection else None,
                "detected": len(detection),
                "one_shot": int(successes.sum()),
                "one_shot_ci95": binomial_interval(int(successes.sum()), len(trials))
                if trials[0]["phase"]
                else None,
                "false_switches": sum(row["false_switches"] for row in trials),
                "guarded_s_mean": float(np.mean([row["guarded_ticks"] * DT for row in trials])),
                "soft_limit_ticks": sum(row["soft_limit_ticks"] for row in trials),
                "trip_ticks": sum(row["trip_ticks"] for row in trials),
                "recovery_s": float(np.median(recovery)) if recovery else None,
                "control_p99_us": float(np.median([row["control_p99_us"] for row in trials])),
                "cycle_misses": sum(row["cycle_misses"] for row in trials),
            }
        )
    return summaries


def scale(channels: Iterable[int], seed: int, archive: Archive, progress=print) -> list[dict]:
    rows = []
    for count in channels:
        scenario = replace(SCENARIOS["rc-composed"], name=f"scale-{count}", channels=count)
        if count == 1:
            scenario = replace(scenario, offset=0)
        for mode in ("fixed", "parameter", "composed"):
            results = simulate(scenario, mode, seed, archive).metrics
            rows.append(results)
        progress(f"Measured {count} channels")
    return rows


def boundary(seeds: Iterable[int], archive: Archive, progress=print) -> list[dict]:
    rows = []
    for intensity in (0.10, 0.20, 0.35, 0.55, 0.75, 1.00):
        for law, base_name in (("linear", "rc-link"), ("sqrt", "tank-link")):
            name = f"{law}-link-{intensity:.2f}"
            scenario = replace(SCENARIOS[base_name], name=name, link_scale=intensity)
            for seed in seeds:
                for mode in ("fixed", "composed"):
                    row = simulate(scenario, mode, seed, archive).metrics
                    row["relative_coupling"] = intensity
                    rows.append(row)
            progress(f"Measured {name}")
    return rows


def release_latency(seeds: Iterable[int], archive: Archive, progress=print) -> list[dict]:
    rows = []
    for name in ("rc-composed", "tank-composed"):
        for lag in (0.0, 0.2, 0.5, 1.0, 2.0, 5.0):
            scenario = replace(SCENARIOS[name], name=f"{name} ({lag:g}s release latency)")
            for seed in seeds:
                rows.append(simulate(scenario, "composed", seed, archive, activation_lag=lag).metrics)
            progress(f"Measured {scenario.name}")
    return rows


def save_study(output: Path, rows: list[dict], archive: Archive, **metadata) -> None:
    output.mkdir(parents=True, exist_ok=True)
    with (output / "trials.jsonl").open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, allow_nan=False) + "\n")
    summary = summarize(rows)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    (output / "manifest.json").write_text(
        json.dumps(
            {
                "created": datetime.now(UTC).isoformat(),
                "platform": platform.platform(),
                "python": platform.python_version(),
                "numpy": np.__version__,
                "dt_s": DT,
                "steps": EPISODE_STEPS,
                "archive_trials": [item.trial for item in archive.records],
                **metadata,
            },
            indent=2,
        )
        + "\n"
    )
    lines = [
        "# Paired trial summary",
        "",
        "| Scenario | Controller | Trials | Post MAE | Δ vs fixed (95% CI) | Detected | One shot | False switches | Control p99 µs | Cycle misses |",
        "| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summary:
        delta = "-" if row["paired_delta"] is None else f"{row['paired_delta']:+.4f}"
        if row["paired_ci95"]:
            delta += f" [{row['paired_ci95'][0]:+.4f}, {row['paired_ci95'][1]:+.4f}]"
        phase = f"{row['detected']}/{row['n']}" if row["phase"] else "-"
        shots = f"{row['one_shot']}/{row['n']}" if row["phase"] else "-"
        lines.append(
            f"| {row['scenario']} | {row['mode']} | {row['n']} | {row['post_mae']:.4f} | {delta} | "
            f"{phase} | {shots} | {row['false_switches']} | {row['control_p99_us']:.1f} | {row['cycle_misses']} |"
        )
    (output / "report.md").write_text("\n".join(lines) + "\n")
