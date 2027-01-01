"""Development-only policy search and a frozen, paired transfer study."""

import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from itertools import product
from math import comb
from pathlib import Path
from statistics import mean, median

import numpy as np

from .lab import DEVELOPMENT_SEEDS, MODES, PROFILES, TASKS, environment, run_case

VALIDATION_SEEDS = (331, 337)
REVISION_SEEDS = (347, 349, 353, 359)
DIAGNOSTIC_SEEDS = tuple(range(8101, 8121))
BOUNDS = {
    "cloth": {"speed": (0.15, 0.57), "lift": (0.028, 0.070), "elevation": (0.0, 0.057)},
    "acrobat": {
        "extension_lead": (0.06, 0.40),
        "contraction": (1.38, 2.62),
        "trim": (-0.4, 0.4),
        "tuck_gain": (0.0, 1.5),
        "settle_after": (0.08, 0.34),
    },
    "pen": {
        "push": (0.008, 0.025),
        "push_rate": (5.0, 18.0),
        "brake_lead": (0.0, 0.115),
        "pinch": (0.0, 0.006),
    },
}
CHOICES = {
    "acrobat": {"allocation": ("projected", "least-squares"), "recovery": ("original", "yaw", "settle")},
    "pen": {"transfer": ("independent", "paired", "centered", "reach")},
}


@dataclass(frozen=True)
class Recipe:
    task: str
    mode: str
    parameters: dict

    def __post_init__(self) -> None:
        if self.task not in TASKS or self.mode not in MODES or not isinstance(self.parameters, dict):
            raise ValueError("Invalid physics recipe task, mode or parameters")
        for name, value in self.parameters.items():
            if value in CHOICES.get(self.task, {}).get(name, ()):
                continue
            bounds = BOUNDS[self.task].get(name)
            if bounds is None or type(value) not in (int, float) or not bounds[0] <= value <= bounds[1]:
                raise ValueError(f"Invalid {self.task} recipe parameter {name}")


def read_recipes(path: Path) -> dict[tuple[str, str], Recipe]:
    raw = json.loads(path.read_text())
    if raw.get("version") != 1 or not isinstance(raw.get("recipes"), list):
        raise ValueError("Expected a version 1 physics recipe archive")
    recipes = [Recipe(**item) for item in raw["recipes"]]
    indexed = {(item.task, item.mode): item for item in recipes}
    if len(indexed) != len(recipes):
        raise ValueError("Recipe archive has duplicate task and mode entries")
    return indexed


def parameters_for(path: Path | None, task: str, mode: str) -> dict | None:
    if path is None:
        return None
    recipe = read_recipes(path).get((task, mode))
    if recipe is None:
        raise ValueError(f"The archive has no {mode} recipe for {task}")
    return recipe.parameters


def _candidates(task: str, mode: str) -> list[Recipe]:
    variants = [{}]
    if task == "cloth":
        parameter = "lift" if mode == "hybrid" else "elevation"
        lifts = (0.045, 0.054, 0.063) if mode == "hybrid" else (0.019, 0.032, 0.048)
        variants.extend({"speed": speed, parameter: lift} for speed, lift in product((0.33, 0.44), lifts))
    if task == "acrobat":
        variants.extend(
            {"extension_lead": lead, "contraction": tuck}
            for lead, tuck in product((0.09, 0.19, 0.29), (1.86, 2.20, 2.55))
        )
        if mode != "fixed":
            variants.extend(
                {"extension_lead": lead, "contraction": 2.19, "tuck_gain": gain}
                for lead, gain in product((0.09, 0.18), (0.44, 0.88))
            )
        if mode == "hybrid":
            variants.extend({**values, "allocation": "projected"} for values in list(variants))
    if task == "pen":
        variants.extend(
            {"push_rate": rate, "push": push} for rate, push in product((6.2, 9.0, 11.5), (0.012, 0.017))
        )
        if mode != "fixed":
            variants.extend(
                {"push_rate": 8.0, "push": push, "brake_lead": lead}
                for push, lead in product((0.0145, 0.0185), (0.012, 0.034, 0.044))
            )
    return [Recipe(task, mode, config) for config in variants]


def _run(job: tuple[Recipe, str, int]) -> dict:
    recipe, profile, seed = job
    _, trial = run_case(recipe.task, profile, seed, recipe.mode, recipe.parameters)
    return trial.outcome


def _jobs(
    recipes: list[Recipe], profiles: tuple[str, ...], seeds: tuple[int, ...]
) -> list[tuple[Recipe, str, int]]:
    return [(recipe, profile, seed) for recipe, profile, seed in product(recipes, profiles, seeds)]


def _quality(result: dict) -> float:
    if result["task"] == "cloth":
        finish = result["clear_s"] or 5.8
        return result["trailing_edge_m"] - 0.10 * finish - 1.4 * result["peak_stretch"]
    if result["task"] == "acrobat":
        angle = result["touchdown_rotation_deg"] or 0
        return result["stable_s"] - abs(angle - 360) / 150 - float(result["body_strike"])
    return result["retained_s"] - abs(result["rotation_deg"] - 360) / 160 - float(result["dropped"])


def _rank(results: list[dict]) -> tuple[int, float]:
    return sum(row["success"] for row in results), mean(map(_quality, results))


def _gate(before: list[dict], after: list[dict], profiles: tuple[str, ...]) -> bool:
    return all(
        sum(row["success"] for row in after if row["profile"] == profile)
        >= sum(row["success"] for row in before if row["profile"] == profile)
        for profile in profiles
    ) and all(row["finite"] and row["warnings"] == 0 for row in after)


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def train(tasks: tuple[str, ...], directory: Path, workers: int = 1) -> dict:
    fitted = []
    receipts = []
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for task in tasks:
            profiles = tuple(profile for profile in PROFILES[task] if profile != "compound")
            for mode in MODES:
                candidates = _candidates(task, mode)
                development = _jobs(candidates, profiles, DEVELOPMENT_SEEDS)
                raw = list(executor.map(_run, development, chunksize=len(DEVELOPMENT_SEEDS)))
                count = len(profiles) * len(DEVELOPMENT_SEEDS)
                scores = [_rank(raw[i : i + count]) for i in range(0, len(raw), count)]
                ranking = sorted(range(len(candidates)), key=scores.__getitem__, reverse=True)
                validation = _jobs([candidates[index] for index in ranking], profiles, VALIDATION_SEEDS)
                tested = list(executor.map(_run, validation, chunksize=len(VALIDATION_SEEDS)))
                size = len(profiles) * len(VALIDATION_SEEDS)
                checks = {index: tested[i * size : (i + 1) * size] for i, index in enumerate(ranking)}
                admissible = [index for index in ranking if _gate(checks[0], checks[index], profiles)]
                winner = admissible[0] if admissible else 0
                fitted.append(asdict(candidates[winner]))
                receipts.append(
                    {
                        "task": task,
                        "mode": mode,
                        "selected": winner,
                        "profiles": profiles,
                        "candidates": [
                            {
                                "parameters": candidate.parameters,
                                "development_successes": scores[index][0],
                                "development_quality": scores[index][1],
                                "validation_successes": _rank(checks[index])[0],
                                "gate": index in admissible,
                            }
                            for index, candidate in enumerate(candidates)
                        ],
                    }
                )
                print(
                    f"{task} {mode}: {scores[winner][0]}/{count} development successes, "
                    f"{_rank(checks[winner])[0]}/{size} gate successes",
                    flush=True,
                )
                _write_json(directory / "search-progress.json", {"receipts": receipts})
    archive = {
        "version": 1,
        "environment": environment(),
        "recipes": fitted,
        "development_seeds": DEVELOPMENT_SEEDS,
        "validation_seeds": VALIDATION_SEEDS,
        "receipts": receipts,
    }
    _write_json(directory / "recipes.json", archive)
    return archive


def _revision_candidates(original: Recipe) -> list[Recipe]:
    base = original.parameters
    if original.task == "acrobat":
        changes = [{"recovery": "yaw"}]
        changes.extend(
            {"recovery": "settle", "settle_after": delay, "tuck_gain": gain}
            for delay, gain in product((0.09, 0.16, 0.23), (0.55, 0.88))
        )
    else:
        changes = [
            {"transfer": "reach", "push": push, "push_rate": rate, "brake_lead": lead, "pinch": pinch}
            for push, rate, lead, pinch in product(
                (0.012, 0.015, 0.018), (6.5, 9.8), (0.018, 0.032), (0.0011, 0.0032, 0.0046)
            )
        ]
        changes.extend(
            {"transfer": transfer, "push": 0.015, "push_rate": 8.3, "brake_lead": 0.024}
            for transfer in ("paired", "centered")
        )
    return [original, *(Recipe(original.task, original.mode, {**base, **delta}) for delta in changes)]


def _revision_trial(job: tuple[Recipe, str, int, bool]) -> dict:
    recipe, profile, seed, fine = job
    _, trial = run_case(recipe.task, profile, seed, recipe.mode, recipe.parameters, fine=fine)
    return trial.outcome


def _robust_rank(rows: list[dict]) -> tuple[int, int, float]:
    counts = [sum(row["success"] for row in rows if row["fine"] == fine) for fine in (False, True)]
    return min(counts), sum(counts), mean(map(_quality, rows))


def revise(source: Path, directory: Path, workers: int) -> dict:
    archive = read_recipes(source)
    receipts = []
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for task in ("acrobat", "pen"):
            baseline = archive[task, "hybrid"]
            profiles = PROFILES[task]
            candidates = _revision_candidates(baseline)
            diagnostic = list(product(("compound",), DIAGNOSTIC_SEEDS, (False, True)))
            validation = list(product(profiles, REVISION_SEEDS, (False, True)))

            def evaluate(recipes: list[Recipe], cases: list[tuple[str, int, bool]]) -> list[list[dict]]:
                jobs = [(recipe, *case) for recipe in recipes for case in cases]
                rows = list(executor.map(_revision_trial, jobs, chunksize=8))
                return [rows[i : i + len(cases)] for i in range(0, len(rows), len(cases))]

            found, checked = evaluate(candidates, diagnostic), evaluate(candidates, validation)
            rows = []
            for candidate, dev, gate_rows in zip(candidates, found, checked, strict=True):
                accepted = all(
                    _gate(
                        [row for row in checked[0] if row["fine"] == fine],
                        [row for row in gate_rows if row["fine"] == fine],
                        profiles,
                    )
                    for fine in (False, True)
                )
                rows.append(
                    {
                        "recipe": asdict(candidate),
                        "diagnostic": _robust_rank(dev),
                        "validation": _robust_rank(gate_rows),
                        "gate": accepted,
                    }
                )
            ordered = sorted(range(len(rows)), key=lambda index: rows[index]["diagnostic"], reverse=True)
            picked = next((index for index in ordered if rows[index]["gate"]), 0)
            archive[task, "hybrid"] = candidates[picked]
            receipts.append({"task": task, "selected": picked, "candidates": rows})
            print(
                f"{task} revision {'accepted' if picked else 'kept existing'} {rows[picked]['recipe']['parameters']}",
                flush=True,
            )
    result = {
        "version": 1,
        "environment": environment(),
        "recipes": [asdict(item) for item in archive.values()],
        "parent": str(source),
        "diagnostic_seeds": DIAGNOSTIC_SEEDS,
        "validation_seeds": REVISION_SEEDS,
        "receipts": receipts,
    }
    _write_json(directory / "recipes.json", result)
    return result


def _table(rows: list[dict]) -> list[dict]:
    groups: dict[tuple[str, str, str], list[dict]] = {}
    for row in rows:
        groups.setdefault((row["task"], row["profile"], row["mode"]), []).append(row)
    return [
        {
            "task": task,
            "profile": profile,
            "mode": mode,
            "successes": sum(item["success"] for item in group),
            "trials": len(group),
            "deadline_misses": sum(item["deadline_misses"] for item in group),
            "group_median_tick_p99_us": median(item["tick_p99_us"] for item in group),
            "group_median_controller_p99_us": median(item["controller_p99_us"] for item in group),
            "group_median_physics_p99_us": median(item["physics_p99_us"] for item in group),
            "worst_tick_us": max(item["tick_max_us"] for item in group),
        }
        for (task, profile, mode), group in groups.items()
    ]


def _markdown(groups: list[dict]) -> str:
    lines = [
        "# Paired 3-D physics trials",
        "",
        "| Task | Perturbation | Controller | Successes | Median controller p99 | Median physics p99 | Missed ticks |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for row in groups:
        lines.append(
            f"| {row['task']} | {row['profile']} | {row['mode']} | {row['successes']}/{row['trials']} | "
            f"{row['group_median_controller_p99_us']:.1f} µs | {row['group_median_physics_p99_us']:.1f} µs | "
            f"{row['deadline_misses']} |"
        )
    return "\n".join(lines) + "\n"


def _paired(rows: list[dict]) -> list[dict]:
    matched: dict[tuple[str, str], dict[str, dict[int, bool]]] = {}
    for row in rows:
        modes = matched.setdefault((row["task"], row["profile"]), {})
        modes.setdefault(row["mode"], {})[row["seed"]] = row["success"]
    comparisons = []
    for (task, profile), modes in matched.items():
        hybrid = modes["hybrid"]
        for baseline, items in modes.items():
            if baseline == "hybrid":
                continue
            if hybrid.keys() != items.keys():
                raise ValueError("Success comparisons require identical seeds")
            wins = sum(hybrid[seed] and not items[seed] for seed in hybrid)
            losses = sum(items[seed] and not hybrid[seed] for seed in hybrid)
            odds = wins + losses
            p = min(1.0, 2 * sum(comb(odds, k) for k in range(min(wins, losses) + 1)) / 2**odds)
            comparisons.append(
                {
                    "task": task,
                    "profile": profile,
                    "baseline": baseline,
                    "n": len(hybrid),
                    "hybrid_only": wins,
                    "baseline_only": losses,
                    "paired_exact_p": p,
                }
            )
    return comparisons


def _score_test(recipe: Recipe, profile: str, seed: int, fine: bool, audit: bool) -> dict:
    case = recipe.task, profile, seed, recipe.mode, recipe.parameters
    plant, result = run_case(*case, fine=fine)
    row = result.outcome
    if audit and recipe.task in ("acrobat", "pen"):
        checked_plant, checked = run_case(*case, fine=fine, audit=True)
        if (
            not np.array_equal(plant.data.qpos, checked_plant.data.qpos)
            or not np.array_equal(plant.data.qvel, checked_plant.data.qvel)
            or result.transitions != checked.transitions
        ):
            raise RuntimeError(f"Contact audit did not reproduce {recipe.task} seed {seed}")
        row["sampled_success"] = row["success"]
        for key in (
            "success",
            "contact_audited",
            "substep_body_strike",
            "substep_drop",
            "loaded_finger_contact_substeps",
            "peak_finger_force_n",
        ):
            if key in checked.outcome:
                row[key] = checked.outcome[key]
    return row


def benchmark(
    tasks: tuple[str, ...],
    seeds: tuple[int, ...],
    directory: Path,
    archive_path: Path,
    *,
    nominal: bool = False,
    reference: Path | None = None,
    fine: bool = False,
    audit: bool = False,
) -> dict:
    excluded = DEVELOPMENT_SEEDS + VALIDATION_SEEDS + (DIAGNOSTIC_SEEDS + REVISION_SEEDS if reference else ())
    if set(seeds) & set(excluded):
        raise ValueError("Test seeds must be disjoint from development and gate seeds")
    recipes = read_recipes(archive_path)
    comparison = read_recipes(reference) if reference else None
    modes = (*MODES, "original-hybrid") if comparison else MODES
    directory.mkdir(parents=True, exist_ok=True)
    rows = []
    with (directory / "trials.jsonl").open("w") as raw:
        for task in tasks:
            profiles = ("nominal", "compound") if nominal else ("compound",)
            for profile in profiles:
                for seed in seeds:
                    order = modes[seed % len(modes) :] + modes[: seed % len(modes)]
                    for mode in order:
                        recipe = (
                            comparison[task, "hybrid"] if mode == "original-hybrid" else recipes[task, mode]
                        )
                        result = _score_test(recipe, profile, seed, fine, audit)
                        result["mode"] = mode
                        raw.write(json.dumps(result, allow_nan=False) + "\n")
                        raw.flush()
                        rows.append(result)
                print(f"Finished {task} {profile}: {len(seeds)} matched seeds", flush=True)
    groups = _table(rows)
    report = {
        "environment": environment(),
        "seeds": seeds,
        "groups": groups,
        "paired": _paired(rows),
        "archive": str(archive_path),
        "reference": str(reference) if reference else None,
        "fine": fine,
        "contact_audit": audit,
    }
    _write_json(directory / "report.json", report)
    (directory / "summary.md").write_text(_markdown(groups))
    return report
