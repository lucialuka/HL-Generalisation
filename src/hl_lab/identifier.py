"""Bounded, projected estimates and forward-block residuals."""

from dataclasses import dataclass

import numpy as np

from .model import DT, MAX_DELAY, Structure, Vector, drain, exchange, nominal

WINDOW = 70
SPAN = 4
MIN_STEPS = WINDOW + MAX_DELAY
VALIDATION = 20


@dataclass(frozen=True)
class Fit:
    structure: Structure
    coefficients: Vector
    residual: float
    folds: tuple[float, float]
    excitation: float
    gain_ok: bool


@dataclass(frozen=True)
class Snapshot:
    states: Vector
    commands: Vector

    def __post_init__(self) -> None:
        if len(self.states) != len(self.commands) + 1:
            raise ValueError("expected one more state than command")


class Identification:
    """Prefer held-out forward errors to in-sample derivative residuals."""

    def __init__(self, snapshot: Snapshot, law: str):
        y = snapshot.states
        self.commands = snapshot.commands
        self.law = law
        self.starts = np.arange(len(y) - 1 - WINDOW, len(y) - SPAN)
        self.loss = self._sum(drain(y, law)[:-1] / 2 + drain(y, law)[1:] / 2)
        self.target = (y[self.starts + SPAN] - y[self.starts]) / (SPAN * DT)
        self.join: dict[int, Vector] = {}
        self.input: dict[int, Vector] = {}
        self.y = y

    def _sum(self, values: Vector, delay: int = 0) -> Vector:
        starts = self.starts - delay
        return sum(values[starts + index] for index in range(SPAN)) / SPAN

    def regressors(self, structure: Structure) -> Vector:
        if structure.delay not in self.input:
            self.input[structure.delay] = self._sum(self.commands, structure.delay)
        columns = [-self.loss, self.input[structure.delay]]
        if structure.offset:
            if structure.offset not in self.join:
                flows = exchange(self.y, self.law, structure.offset)
                self.join[structure.offset] = self._sum((flows[:-1] + flows[1:]) * 0.5)
            columns.append(self.join[structure.offset])
        return np.stack(columns, axis=-1)

    def fit(self, structure: Structure, prior: Vector | None = None) -> Fit:
        design = self.regressors(structure)
        prior = nominal(structure.law)[: structure.size] if prior is None else prior
        end = len(design) - VALIDATION - SPAN
        x = design[:end]
        y = self.target[:end]
        # Recent samples count more during drift. All fits use identical folds.
        weight = np.geomspace(0.35, 1.0, num=end)
        gram = np.einsum("tni,tnj,t->nij", x, x, weight) / weight.sum()
        rhs = np.einsum("tni,tn,t->ni", x, y, weight) / weight.sum()
        ridge = np.array([0.00015, 0.00015, 0.00035])[: structure.size]
        solved = np.linalg.solve(gram + np.diag(ridge), (rhs + ridge * prior)[..., None])[..., 0]
        lower = np.array([0.08, 0.0, 0.0])[: structure.size]
        upper = np.array([12.0, 12.0, 9.0])[: structure.size]
        theta = np.clip(solved, lower, upper)
        residual = self.target[-VALIDATION:] - np.einsum("tni,ni->tn", design[-VALIDATION:], theta)
        delta = residual * (SPAN * DT)
        fold_size = (VALIDATION - SPAN) // 2
        folds = (_rmse(delta[:fold_size]), _rmse(delta[-fold_size:]))
        excitation = float(np.quantile(np.linalg.eigvalsh(gram)[:, 0], 0.25))
        gain_ok = bool(np.all(theta[:, 1] >= 0.30))
        return Fit(structure, theta, _rmse(delta), folds, excitation, gain_ok)


def _rmse(values: Vector) -> float:
    return float(np.sqrt(np.mean(values**2)))
