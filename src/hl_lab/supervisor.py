"""Distinguish parameter changes from supported structural changes."""

from dataclasses import dataclass

import numpy as np

from .control import Controller, Plan
from .identifier import Fit, Identification, Snapshot
from .memory import Archive
from .model import Structure, nominal

MODES = ("fixed", "parameter", "switch", "episode", "composed", "oracle")
EVERY = 10
EXCITATION = 0.00055
STRUCTURE_EXCITATION = 0.00012
RESIDUAL_FLOOR = 0.0026
# Require a material improvement on each chronological validation block.
RELATIVE_GAIN = 0.26
MIN_GAIN = 0.00055
ADEQUACY = 0.0042
CONFIRMATIONS = 2
DWELL = 35
GUARD_ERROR = 0.070
BASE_DELAYS = (0, 5, 10)
BASE_OFFSETS = (0, 1)


@dataclass(frozen=True)
class Assessment:
    incumbent: Fit
    best: Fit
    candidates: tuple[Fit, ...]


def portfolio(
    law: str, channels: int, mode: str, archive: Archive, extra: tuple[Structure, ...] = ()
) -> tuple[Structure, ...]:
    initial = Structure(law)
    if mode in ("parameter", "fixed"):
        return (initial,)
    if mode == "episode":
        candidates = archive.structures(law) | {initial}
    else:
        candidates = {Structure(law, delay, offset) for delay in BASE_DELAYS for offset in BASE_OFFSETS}
        candidates.update(structure for structure in extra if structure.law == law)
    return tuple(sorted(structure for structure in candidates if structure.offset * 2 <= channels))


def assess(
    snapshot: Snapshot,
    plan: Plan,
    candidates: tuple[Structure, ...],
    archive: Archive,
    mode: str,
) -> Assessment:
    identifier = Identification(snapshot, plan.structure.law)
    context = np.median(plan.coefficients, axis=0)
    fits = []
    for structure in candidates:
        prior = nominal(structure.law)[: structure.size]
        if mode in ("composed", "episode"):
            prior = archive.prior(structure, context, compose=mode == "composed")
        fits.append(identifier.fit(structure, prior))
    current = next(fit for fit in fits if fit.structure == plan.structure)
    eligible = [
        fit for fit in fits if fit.gain_ok and fit.excitation >= STRUCTURE_EXCITATION and _supported_link(fit)
    ]
    # A small prior penalty prefers a simpler interpretation at the noise floor.
    best = min(
        eligible or [current],
        key=lambda fit: fit.residual + 0.00019 * (bool(fit.structure.delay) + bool(fit.structure.offset)),
    )
    return Assessment(current, best, tuple(fits))


def _supported_link(fit: Fit) -> bool:
    if not fit.structure.offset:
        return True
    # Reject links that explain an isolated channel but fail to support the
    # symmetric mechanism across the ring. This is an effect-size criterion.
    minimum = 0.45 if fit.structure.law == "linear" else 0.22
    return bool(np.quantile(fit.coefficients[:, 2], 0.25) >= minimum)


@dataclass(frozen=True)
class Decision:
    state: str = "initializing"
    residual: float | None = None
    alternative: float | None = None
    excitation: float | None = None
    candidate: str | None = None
    event: str | None = None


class Gate:
    def __init__(self, activation_ticks: int = 0):
        self.last_switch = -DWELL
        self.pending: Structure | None = None
        self.activation_ticks = activation_ticks
        self.available_at: int | None = None
        self.confirmations = 0
        self.unsupported = 0
        self.healthy = 0
        self.decision = Decision()

    def update(
        self, k: int, controller: Controller, assessment: Assessment, tracking_error: float
    ) -> Decision:
        current, best = assessment.incumbent, assessment.best
        state, event = "tracking", None
        failure = current.residual > RESIDUAL_FLOOR or not current.gain_ok
        material = all(
            old - new >= max(MIN_GAIN, RELATIVE_GAIN * old) for old, new in zip(current.folds, best.folds)
        )
        structural = (
            failure and best.structure != current.structure and material and max(best.folds) <= ADEQUACY
        )
        if structural and k - self.last_switch >= DWELL:
            if self.pending != best.structure:
                self.available_at = None
            self.confirmations = self.confirmations + 1 if self.pending == best.structure else 1
            self.pending = best.structure
            state = "confirming"
            if self.confirmations >= CONFIRMATIONS:
                if self.available_at is None:
                    self.available_at = k + self.activation_ticks
                if k >= self.available_at:
                    controller.install(Plan.from_fit(best))
                    controller.set_guarded(False)
                    state, event = "switched", "phase-switch"
                    self.last_switch = k
                    self.confirmations = self.unsupported = self.healthy = 0
                    self.pending = None
                else:
                    state = "awaiting-release"
        else:
            self.confirmations = 0
            self.pending = None
            self.available_at = None
            if failure:
                state = "dwell" if k - self.last_switch < DWELL else "insufficient-evidence"
                self.unsupported += 1
                self.healthy = 0
                needs_guard = not current.gain_ok or tracking_error >= GUARD_ERROR or controller.guarded
                if self.unsupported >= CONFIRMATIONS and state != "dwell" and needs_guard:
                    event = "abstain" if not controller.guarded else None
                    controller.set_guarded(True)
                    state = "abstaining"
            elif current.excitation >= EXCITATION:
                self.unsupported = 0
                self.healthy += 1
                if self.healthy >= CONFIRMATIONS and controller.guarded:
                    controller.set_guarded(False)
                    event = "resume"
                theta = controller.plan.coefficients
                # Limit each install's drift. PI state is remapped on activation.
                step = np.clip(0.34 * (current.coefficients - theta), -0.30, 0.30)
                controller.install(Plan(current.structure, theta + step))
                state = "retuning"
            else:
                state = "low-excitation"
                self.healthy = 0
        self.decision = Decision(
            state, current.residual, best.residual, best.excitation, best.structure.name, event
        )
        return self.decision
