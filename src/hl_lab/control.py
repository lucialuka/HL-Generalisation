"""Deterministic control path. Identification and agent calls live outside it."""

from dataclasses import dataclass

import numpy as np

from .identifier import Fit
from .model import (
    DT,
    MAX_DELAY,
    Structure,
    Vector,
    drain,
    exchange,
    held_input_step,
    nominal,
)

SOFT_LIMIT = 0.86
TRIP_LIMIT = 0.94
SLEW = 0.24


@dataclass(frozen=True)
class Plan:
    structure: Structure
    coefficients: Vector

    @classmethod
    def initial(cls, law: str, channels: int) -> "Plan":
        return cls(Structure(law), np.tile(nominal(law)[:2], (channels, 1)))

    @classmethod
    def from_fit(cls, fit: Fit) -> "Plan":
        return cls(fit.structure, fit.coefficients)


class Controller:
    """Projected model feedforward, PI feedback and optional delay compensation."""

    def __init__(self, plan: Plan):
        channels = len(plan.coefficients)
        self.plan = plan
        self.integral = np.zeros(channels)
        self.command = np.zeros(channels)
        self.history = np.zeros((MAX_DELAY, channels))
        self.ticks = 0
        self.trip = False
        self.limited = False
        self.guarded = False
        self.transfer = False
        self._set_gains()

    def install(self, plan: Plan) -> None:
        self.transfer |= plan.structure != self.plan.structure
        self.plan = plan
        self._set_gains()

    def set_guarded(self, guarded: bool) -> None:
        if guarded != self.guarded:
            self.guarded = guarded
            self.transfer = True

    def _set_gains(self) -> None:
        structure, theta = self.plan.structure, self.plan.coefficients
        bandwidth = min(4.8, 0.90 / max(DT, structure.delay * DT))
        damping = theta[:, 0] * (0.8 if structure.law == "sqrt" else 1.0)
        self.kp = np.clip((1.8 * bandwidth - damping) / theta[:, 1], 0.35, 2.75)
        self.ki = np.clip(bandwidth**2 / theta[:, 1], 0.3, 10.0)

    def act(self, y: Vector, preview: Vector, probe: Vector) -> Vector:
        self.trip |= bool(np.any(~np.isfinite(y)) or np.any(y >= TRIP_LIMIT) or np.any(y < -0.035))
        if self.trip:
            self.command = np.zeros_like(self.command)
            self.limited = True
            return self.command

        structure, theta = self.plan.structure, self.plan.coefficients
        delay = 0 if self.guarded else structure.delay
        target = preview[delay]
        velocity = np.clip((preview[delay + 1] - target) / DT, -0.6, 0.6)
        estimate = y
        balance = theta[:, 0] * drain(target, structure.law) + velocity
        if structure.offset:
            balance -= theta[:, 2] * exchange(target, structure.law, structure.offset)
        for age in range(delay, 0, -1):
            applied = self.history[(self.ticks - age) % MAX_DELAY]
            estimate = held_input_step(estimate, applied, structure, theta)

        kp, ki = (0.48, 1.05) if self.guarded else (self.kp, self.ki)
        error = target - estimate
        desired = balance / theta[:, 1] + kp * error
        if self.transfer:
            # Map the outgoing command to the new controller's integral state.
            self.integral = np.clip(self.command - desired - probe, -0.75, 0.75)
            self.transfer = False

        raw = desired + self.integral + probe
        capped = np.clip(raw, 0.0, 0.80 if self.guarded else 1.0)
        safe = np.where(y > SOFT_LIMIT, 0.0, np.clip(capped, self.command - SLEW, self.command + SLEW))
        self.integral = np.clip(self.integral + DT * (ki * error + 9.0 * (safe - raw)), -0.75, 0.75)
        self.limited = bool(np.any(np.abs(safe - raw) > 1e-9))
        self.command = safe
        self.history[self.ticks % MAX_DELAY] = safe
        self.ticks += 1
        return safe
