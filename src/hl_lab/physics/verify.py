"""Numeric refinement, causal trajectory equivalence, and allocation ablations."""

from pathlib import Path

import numpy as np

from .lab import environment, run_case
from .study import _write_json, read_recipes

CHECKS = {
    "cloth": ("clear_s", "trailing_edge_m", "peak_stretch", "penetration_m"),
    "acrobat": ("touchdown_s", "touchdown_rotation_deg", "stable_s", "body_strike"),
    "pen": ("rotation_deg", "peak_center_drift_m", "catch_s", "retained_s", "dropped"),
}


def verify(tasks: tuple[str, ...], seeds: tuple[int, ...], archive: Path, directory: Path) -> dict:
    recipes = read_recipes(archive)
    cases = []
    for task in tasks:
        recipe = recipes[task, "hybrid"]
        for seed in seeds:
            args = task, "compound", seed, recipe.mode, recipe.parameters
            _, native = run_case(*args, capture=True)
            _, separate = run_case(*args, capture=True, batch=False)
            _, fine = run_case(*args, fine=True)
            dq = float(np.max(np.abs(np.asarray(native.qpos) - np.asarray(separate.qpos))))
            dv = float(np.max(np.abs(np.asarray(native.qvel) - np.asarray(separate.qvel))))
            row = {
                "task": task,
                "seed": seed,
                "same_commands": bool(np.array_equal(native.control, separate.control)),
                "max_qpos_delta": dq,
                "max_qvel_delta": dv,
                "native_p99_us": native.outcome["tick_p99_us"],
                "single_step_p99_us": separate.outcome["tick_p99_us"],
                "regular": {
                    name: native.outcome[name]
                    for name in ("dt_s", "nv", "success", "warnings", *CHECKS[task])
                },
                "refined": {
                    name: fine.outcome[name] for name in ("dt_s", "nv", "success", "warnings", *CHECKS[task])
                },
            }
            if task == "acrobat":
                alternate = dict(recipe.parameters)
                original = alternate.get("allocation", "least-squares")
                alternate["allocation"] = "projected" if original == "least-squares" else "least-squares"
                _, ablation = run_case(task, "compound", seed, recipe.mode, alternate)
                ablation_keys = ("controller_p99_us", "success", "stable_s", "body_strike")
                row["support_allocation"] = {
                    original: {name: native.outcome[name] for name in ablation_keys},
                    alternate["allocation"]: {name: ablation.outcome[name] for name in ablation_keys},
                }
            cases.append(row)
            print(
                f"{task} seed {seed}, substep state delta {dq:g}, refined success {fine.outcome['success']}",
                flush=True,
            )
    report = {"environment": environment(), "cases": cases}
    _write_json(directory / "verification.json", report)
    return report
