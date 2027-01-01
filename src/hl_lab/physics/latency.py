"""Compare contact solver latency while retaining the same continuum mesh."""

import json
from pathlib import Path
from statistics import median

from .cloth import Cloth
from .lab import disturbance, environment, integrate
from .study import _write_json, parameters_for

REFERENCE = ("CG", 45, 1e-8)
SOLVERS = (
    REFERENCE,
    ("CG", 28, 1e-8),
    ("CG", 16, 1e-8),
    ("CG", 9, 1e-8),
    ("Newton", 14, 1e-8),
    ("CG", 21, 5e-7),
    ("CG", 24, 3e-7),
    ("CG", 28, 1e-7),
    ("CG", 34, 3e-8),
)


def qualified_settings(path: Path) -> tuple[str, int, float]:
    selected = json.loads(path.read_text()).get("selected")
    if not isinstance(selected, dict) or selected.get("equivalence_gate") is not True:
        raise ValueError("The solver report contains no qualified configuration")
    result = selected.get("solver"), selected.get("iterations"), selected.get("tolerance")
    if result not in SOLVERS:
        raise ValueError("The solver report contains an unknown configuration")
    return result


def latency(seeds: tuple[int, ...], archive: Path, directory: Path, confirm: Path | None = None) -> dict:
    parameters = parameters_for(archive, "cloth", "hybrid")
    configurations = SOLVERS
    if confirm is not None:
        qualified_settings(confirm)
        previous = json.loads(confirm.read_text())
        benchmarks = {
            (row["solver"], row["iterations"], row["tolerance"]): row for row in previous["settings"]
        }
        reference_p99 = benchmarks[REFERENCE]["physics_median_p99_us"]
        faster = tuple(
            setting
            for setting in SOLVERS[1:]
            if setting in benchmarks
            and benchmarks[setting]["equivalence_gate"]
            and benchmarks[setting]["physics_median_p99_us"] < reference_p99
        )
        configurations = (REFERENCE, *faster)
    measures = []
    for seed in seeds:
        order = seed % len(configurations)
        for solver, iterations, tolerance in configurations[order:] + configurations[:order]:
            scene = Cloth(
                disturbance("cloth", "compound", seed),
                mode="hybrid",
                solver=solver,
                iterations=iterations,
                tolerance=tolerance,
                **parameters,
            )
            trial = integrate(scene)
            measures.append(
                {
                    **trial.outcome,
                    "solver": solver,
                    "iterations": iterations,
                    "tolerance": tolerance,
                    "seed": seed,
                }
            )
        print(f"Contact timing and strain measured for seed {seed}", flush=True)
    reference = {
        r["seed"]: r for r in measures if (r["solver"], r["iterations"], r["tolerance"]) == REFERENCE
    }
    alternatives = []
    for solver, iterations, tolerance in configurations:
        pair = [
            r
            for r in measures
            if (r["solver"], r["iterations"], r["tolerance"]) == (solver, iterations, tolerance)
        ]
        stretch = max(abs(row["peak_stretch"] - reference[row["seed"]]["peak_stretch"]) for row in pair)
        penetration = max(abs(row["penetration_m"] - reference[row["seed"]]["penetration_m"]) for row in pair)
        clear = max(abs((row["clear_s"] or 5.8) - (reference[row["seed"]]["clear_s"] or 5.8)) for row in pair)
        accepted = (
            stretch <= 0.015
            and penetration <= 0.0015
            and clear <= 0.10
            and all(
                row["success"] == reference[row["seed"]]["success"] and row["finite"] and not row["warnings"]
                for row in pair
            )
        )
        alternatives.append(
            {
                "solver": solver,
                "iterations": iterations,
                "tolerance": tolerance,
                "successes": sum(r["success"] for r in pair),
                "physics_median_p99_us": median(r["physics_p99_us"] for r in pair),
                "median_tick_p99_us": median(r["tick_p99_us"] for r in pair),
                "peak_strain_error": stretch,
                "peak_penetration_error_m": penetration,
                "clear_time_error_s": clear,
                "equivalence_gate": accepted,
            }
        )
    fast = min(
        (row for row in alternatives if row["equivalence_gate"]),
        key=lambda row: row["physics_median_p99_us"],
        default=None,
    )
    result = {
        "environment": environment(),
        "seeds": seeds,
        "selected": fast,
        "settings": alternatives,
        "trials": measures,
        "confirmation_of": str(confirm) if confirm else None,
    }
    _write_json(directory / "latency.json", result)
    return result
