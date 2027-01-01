"""Causal-prefix transfer tests on the ZeMA physical hydraulic rig recordings."""

import json
import shutil
from dataclasses import dataclass
from itertools import combinations, product
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np

from .model import Vector

SOURCE = "https://doi.org/10.5281/zenodo.1323611"
DOWNLOAD = "https://archive.ics.uci.edu/static/public/447/condition+monitoring+of+hydraulic+systems.zip"
COMPONENTS = ("cooler", "valve", "pump", "accumulator")
LEVELS = ((100, 20, 3), (100, 90, 80, 73), (0, 1, 2), (130, 115, 100, 90))
HEALTHY = tuple(values[0] for values in LEVELS)
OPTIONS = np.asarray(list(product(*LEVELS)))
SUPPORTS = OPTIONS != HEALTHY
ATOMS = tuple((i, level) for i, values in enumerate(LEVELS) for level in values[1:])
PREFIXES = (1, 2, 4, 6, 8, 12, 16, 22, 30, 42, 60)
SENSORS = {
    "PS1": 100,
    "PS2": 100,
    "PS3": 100,
    "PS4": 100,
    "PS5": 100,
    "PS6": 100,
    "EPS1": 100,
    "FS1": 10,
    "FS2": 10,
    "TS1": 1,
    "TS2": 1,
    "TS3": 1,
    "TS4": 1,
    "VS1": 1,
}


@dataclass(frozen=True)
class Cycles:
    features: Vector
    settings: np.ndarray
    stable: np.ndarray

    def prefix(self, count: int) -> Vector:
        return self.features[:, :count].reshape(len(self.settings), -1)


def download_zema(path: Path) -> None:
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            with urlopen(DOWNLOAD, timeout=30) as response:
                shutil.copyfileobj(response, handle)
            handle.flush()
            with ZipFile(temporary) as dataset:
                required = {"profile.txt", *(f"{sensor}.txt" for sensor in SENSORS)}
                if not required <= set(dataset.namelist()) or dataset.testzip():
                    raise ValueError("Incomplete or corrupted hydraulic recording archive")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def load_cycles(path: Path) -> Cycles:
    with ZipFile(path) as dataset:
        with dataset.open("profile.txt") as handle:
            profile = np.loadtxt(handle, dtype=int)
        if profile.shape != (2205, 5) or not np.isin(profile[:, 4], (0, 1)).all():
            raise ValueError("Unexpected ZeMA cycle metadata")
        if any(not np.isin(profile[:, i], levels).all() for i, levels in enumerate(LEVELS)):
            raise ValueError("Unexpected ZeMA component settings")
        values = np.empty((len(profile), len(PREFIXES), 2 * len(SENSORS)), dtype=float)
        for index, (sensor, hz) in enumerate(SENSORS.items()):
            with dataset.open(f"{sensor}.txt") as source:
                samples = np.loadtxt(source)
            if samples.shape != (len(profile), 60 * hz) or not np.isfinite(samples).all():
                raise ValueError(f"Invalid {sensor} measurements")
            start = 0
            for block, seconds in enumerate(PREFIXES):
                stop = seconds * hz
                piece = samples[:, start:stop]
                values[:, block, 2 * index] = piece.mean(axis=1)
                values[:, block, 2 * index + 1] = piece.std(axis=1)
                start = stop
    return Cycles(values, profile[:, :4], profile[:, 4] == 0)


def _activation(settings: np.ndarray) -> np.ndarray:
    return np.column_stack([settings[:, component] == grade for component, grade in ATOMS]).astype(float)


def _setting(component: int, grade: int, base: tuple[int, ...] = HEALTHY) -> tuple[int, ...]:
    setting = list(base)
    setting[component] = grade
    return tuple(setting)


@dataclass(frozen=True)
class Calibration:
    features: Vector
    settings: np.ndarray
    groups: np.ndarray
    membership: np.ndarray
    held_x: Vector
    held_settings: np.ndarray
    scale: Vector

    @classmethod
    def fit(cls, features: Vector, settings: np.ndarray) -> "Calibration":
        groups, assignment = np.unique(settings, axis=0, return_inverse=True)
        training, validation = [], []
        for group in range(len(groups)):
            members = np.flatnonzero(assignment == group)
            split = max(1, int(0.7 * len(members)))
            training.extend(members[:split])
            validation.extend(members[split:])
        x, membership = features[training], assignment[training]
        centers = np.array([np.median(x[membership == i], axis=0) for i in range(len(groups))])
        drift = np.std(x - centers[membership], axis=0)
        scale = np.maximum(drift, np.maximum(0.04 * np.ptp(centers, axis=0), 1e-6))
        return cls(
            x / scale,
            settings[training],
            groups,
            membership,
            features[validation] / scale,
            settings[validation],
            scale,
        )

    @property
    def prototypes(self) -> dict[tuple[int, ...], Vector]:
        return {
            tuple(label): np.median(self.features[self.membership == n], axis=0)
            for n, label in enumerate(self.groups)
        }


def _independent(calibration: Calibration, observed: Vector) -> np.ndarray:
    center = calibration.features.mean(axis=0)
    x = calibration.features - center
    contrasts = np.column_stack(
        [calibration.settings[:, i] == level for i, levels in enumerate(LEVELS) for level in levels]
    ).astype(float)
    frequency = np.bincount(calibration.membership)
    w = np.sqrt(1 / frequency[calibration.membership])[:, None]
    design = x * w
    intercept = np.average(contrasts, axis=0, weights=w[:, 0] ** 2)
    rhs = (contrasts - intercept) * w
    if design.shape[0] < design.shape[1]:
        fitted = design.T @ np.linalg.solve(design @ design.T + 3 * np.eye(len(design)), rhs)
    else:
        fitted = np.linalg.solve(design.T @ design + 3 * np.eye(design.shape[1]), design.T @ rhs)
    scores = (observed - center) @ fitted + intercept
    bounds = np.cumsum([0, *(len(levels) for levels in LEVELS)])
    return np.column_stack(
        [
            np.asarray(levels)[np.argmax(scores[:, bounds[i] : bounds[i + 1]], axis=1)]
            for i, levels in enumerate(LEVELS)
        ]
    )


def _templates(calibration: Calibration) -> tuple[Vector, Vector]:
    prototypes = calibration.prototypes
    nominal = prototypes[HEALTHY]
    signatures = np.array([prototypes[_setting(i, grade)] - nominal for i, grade in ATOMS])
    design = _activation(calibration.groups)
    deltas = np.asarray([prototypes[tuple(label)] - nominal for label in calibration.groups])
    ridge = 2 * np.eye(len(ATOMS))
    unary = np.linalg.solve(design.T @ design + ridge, design.T @ deltas + ridge @ signatures)
    additive = nominal + _activation(OPTIONS) @ unary
    pairs = nominal + _activation(OPTIONS) @ signatures
    for i, j in combinations(range(len(ATOMS)), 2):
        a, severity_a = ATOMS[i]
        b, severity_b = ATOMS[j]
        if a == b:
            continue
        label = _setting(b, severity_b, _setting(a, severity_a))
        if label in prototypes:
            interaction = prototypes[label] - nominal - signatures[i] - signatures[j]
            applicable = (OPTIONS[:, a] == severity_a) & (OPTIONS[:, b] == severity_b)
            pairs[applicable] += 0.5 * interaction
    return additive, pairs


def _similarity(observed: Vector, templates: Vector) -> Vector:
    # The common origin reduces cancellation in the squared-distance identity.
    origin = templates[0]
    x, p = observed - origin, templates - origin
    return np.maximum(0, (np.sum(x**2, axis=1)[:, None] + np.sum(p**2, axis=1) - 2 * x @ p.T) / x.shape[1])


def _decode(scores: Vector) -> tuple[np.ndarray, Vector, Vector]:
    nearest = np.argmin(scores, axis=1)
    best = scores[np.arange(len(scores)), nearest]
    second = np.partition(scores, 1, axis=1)[:, 1]
    return nearest, best, (second - best) / np.maximum(best, 1e-6)


def _phase_margin(scores: Vector, nearest: np.ndarray, best: Vector) -> Vector:
    alternatives = np.any(SUPPORTS[None, :, :] != SUPPORTS[nearest, None, :], axis=2)
    rivals = np.where(alternatives, scores, np.inf).min(axis=1)
    return (rivals - best) / np.maximum(best, 1e-6)


def _signature_separation(calibration: Calibration) -> Vector:
    prototypes = calibration.prototypes
    nominal = prototypes[HEALTHY]
    signatures = np.asarray([prototypes[_setting(i, grade)] - nominal for i, grade in ATOMS])
    component_ids = np.asarray([component for component, _ in ATOMS])
    separation = []
    for component in range(len(COMPONENTS)):
        local = signatures[component_ids == component]
        nuisance = signatures[component_ids != component].T
        # Remove changes reproducible by coefficients on other components.
        fit = np.linalg.lstsq(nuisance, local.T, rcond=1e-6)[0]
        independent = local.T - nuisance @ fit
        separation.append(float(np.sqrt(np.mean(independent**2, axis=0)).min()))
    return np.asarray(separation)


def _accuracy(predictions: np.ndarray, truth: np.ndarray) -> dict:
    matches = predictions == truth
    aligned = (predictions != HEALTHY) == (truth != HEALTHY)
    return {
        "exact": float(matches.all(axis=1).mean()),
        "active_set": float(aligned.all(axis=1).mean()),
        "components": dict(zip(COMPONENTS, matches.mean(axis=0).tolist(), strict=True)),
    }


def evaluate_cycles(cycles: Cycles, max_faults: int) -> tuple[dict, list[dict]]:
    count = (cycles.settings != HEALTHY).sum(axis=1)
    fit = cycles.stable & (count <= max_faults)
    testing = cycles.stable & (count > max_faults)
    truth = cycles.settings[testing]
    settings, first = np.unique(truth, axis=0, return_index=True)
    known = set(map(tuple, cycles.settings[fit]))
    if any(tuple(label) in known for label in settings):
        raise ValueError("A held-out setting appears in calibration")
    first_commit = np.full_like(settings, -1)
    committed_at = np.zeros(len(settings), dtype=int)
    phase_committed_at = np.zeros(len(settings), dtype=int)
    phase_support = np.zeros((len(settings), len(COMPONENTS)), dtype=bool)
    previous_support = np.zeros_like(phase_support)
    previous_valid = np.zeros(len(settings), dtype=bool)
    entries = []
    for length, seconds in enumerate(PREFIXES, start=1):
        features = cycles.prefix(length)
        calibration = Calibration.fit(features[fit], cycles.settings[fit])
        x = features[testing][first] / calibration.scale
        additive, paired = _templates(calibration)
        prototypes = calibration.prototypes
        recorded = np.asarray(list(prototypes))
        index = np.argmin(_similarity(x, np.asarray(list(prototypes.values()))), axis=1)
        score = _similarity(x, paired if max_faults == 2 else additive)
        indices, residuals, margins = _decode(score)
        allowance = _similarity(calibration.held_x, paired if max_faults == 2 else additive)
        _, calibration_residuals, _ = _decode(allowance)
        max_residual = float(np.quantile(calibration_residuals, 0.95))
        accept = (residuals <= max_residual) & (margins >= 0.08)
        new = accept & (committed_at == 0)
        first_commit[new] = OPTIONS[indices[new]]
        committed_at[new] = seconds
        separation = _signature_separation(calibration)
        support = SUPPORTS[indices]
        phase_valid = (residuals <= max_residual) & (_phase_margin(score, indices, residuals) >= 0.08)
        phase_valid &= separation.min() >= 0.5
        phase_new = phase_valid & previous_valid & (phase_committed_at == 0)
        phase_new &= np.all(support == previous_support, axis=1)
        phase_support[phase_new] = support[phase_new]
        phase_committed_at[phase_new] = seconds
        previous_support, previous_valid = support, phase_valid
        compatible = np.all(SUPPORTS[None, :, :] == phase_support[:, None, :], axis=2)
        severity = OPTIONS[np.argmin(np.where(compatible, score, np.inf), axis=1)]
        methods = {
            "whole-episode": _accuracy(recorded[index], settings),
            "independent": _accuracy(_independent(calibration, x), settings),
            "additive": _accuracy(OPTIONS[np.argmin(_similarity(x, additive), axis=1)], settings),
        }
        if max_faults == 2:
            methods["pair-corrected"] = _accuracy(OPTIONS[indices], settings)
        entries.append(
            {
                "seconds": seconds,
                "methods": methods,
                "accepted": int(accept.sum()),
                "committed": int((committed_at > 0).sum()),
                "residual_limit": max_residual,
                "calibrated_separation": dict(zip(COMPONENTS, separation.tolist(), strict=True)),
                "phase_committed": int((phase_committed_at > 0).sum()),
            }
        )
    selected = committed_at > 0
    correct = (first_commit == settings).all(axis=1)
    support_correct = ((first_commit != HEALTHY) == (settings != HEALTHY)).all(axis=1)
    phase_selected = phase_committed_at > 0
    phase_correct = (phase_support == (settings != HEALTHY)).all(axis=1)
    data = {
        "max_calibration_faults": max_faults,
        "calibration_cycles": int(fit.sum()),
        "calibration_settings": len(np.unique(cycles.settings[fit], axis=0)),
        "held_out_stable_cycles": int(testing.sum()),
        "held_out_settings": len(settings),
        "methods_by_prefix": entries,
        "first_commit": {
            "coverage": float(selected.mean()),
            "exact_among_all": float((selected & correct).mean()),
            "exact_among_committed": float(correct[selected].mean()) if selected.any() else None,
            "active_set_among_committed": float(support_correct[selected].mean()) if selected.any() else None,
            "median_s": float(np.median(committed_at[selected])) if selected.any() else None,
        },
        "phase_then_severity": {
            "committed": int(phase_selected.sum()),
            "correct_active_sets": int((phase_selected & phase_correct).sum()),
            "correct_final_settings": int((phase_selected & (severity == settings).all(axis=1)).sum()),
            "median_commit_s": float(np.median(phase_committed_at[phase_selected]))
            if phase_selected.any()
            else None,
        },
    }
    table = [
        {
            "max_calibration_faults": max_faults,
            "setting": label.tolist(),
            "first_cycle": int(np.flatnonzero(testing)[index]),
            "committed_s": int(commit) if commit else None,
            "selected": result.tolist() if commit else None,
            "phase_committed_s": int(phase_time) if phase_time else None,
            "phase_active": [name for name, active in zip(COMPONENTS, mask, strict=True) if active]
            if phase_time
            else None,
            "severity_at_60s": final.tolist() if phase_time else None,
        }
        for label, index, commit, result, phase_time, mask, final in zip(
            settings,
            first,
            committed_at,
            first_commit,
            phase_committed_at,
            phase_support,
            severity,
            strict=True,
        )
    ]
    return data, table


def run_zema(data: Path, output: Path) -> dict:
    cycles = load_cycles(data)
    arms, settings = [], []
    for limit in (1, 2):
        arm, per_setting = evaluate_cycles(cycles, limit)
        arms.append(arm)
        settings.extend(per_setting)
    report = {
        "source": SOURCE,
        "cycles": len(cycles.settings),
        "seconds_per_cycle": 60,
        "candidate_settings": len(OPTIONS),
        "sensors": SENSORS,
        "arms": arms,
    }
    output.mkdir(parents=True, exist_ok=True)
    with (output / "settings.jsonl").open("w") as handle:
        for row in settings:
            handle.write(json.dumps(row, allow_nan=False) + "\n")
    results = ["# Transfer across hydraulic hardware settings", ""]
    for arm in arms:
        results.extend(
            [
                f"## Calibration with up to {arm['max_calibration_faults']} changed components",
                "",
                "| Prefix | Method | Exact hardware setting | Correct active components |",
                "| ---: | --- | ---: | ---: |",
            ]
        )
        for prefix in arm["methods_by_prefix"]:
            for key, metrics in prefix["methods"].items():
                results.append(
                    f"| {prefix['seconds']} s | {key} | {metrics['exact']:.1%} | {metrics['active_set']:.1%} |"
                )
        results.append("")
    (output / "summary.md").write_text("\n".join(results) + "\n")
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report
