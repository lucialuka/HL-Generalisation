"""Plant signatures and small, reusable physical model components."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

DT = 0.02
MAX_DELAY = 24
MAX_OFFSET = 4
Vector = NDArray[np.float64]


@dataclass(frozen=True, order=True)
class Structure:
    law: str
    delay: int = 0
    offset: int = 0

    def __post_init__(self) -> None:
        if self.law not in ("linear", "sqrt"):
            raise ValueError("law must be linear or sqrt")
        if type(self.delay) is not int or not 0 <= self.delay <= MAX_DELAY:
            raise ValueError(f"delay must be an integer in [0, {MAX_DELAY}]")
        if type(self.offset) is not int or not 0 <= self.offset <= MAX_OFFSET:
            raise ValueError(f"offset must be an integer in [0, {MAX_OFFSET}]")

    @property
    def name(self) -> str:
        return f"{self.law}/d{self.delay}/g{self.offset}"

    @property
    def size(self) -> int:
        return 2 + bool(self.offset)


def drain(y: Vector, law: str) -> Vector:
    return np.sqrt(np.maximum(y, 0.0)) if law == "sqrt" else y


def exchange(y: Vector, law: str, offset: int) -> Vector:
    left = np.roll(y, offset, axis=-1) - y
    right = np.roll(y, -offset, axis=-1) - y
    if law == "sqrt":
        left = np.sign(left) * np.sqrt(np.abs(left))
        right = np.sign(right) * np.sqrt(np.abs(right))
    return (left + right) * 0.5


def derivative(y: Vector, u: Vector, structure: Structure, coefficients: Vector) -> Vector:
    rate = coefficients[:, 1] * u - coefficients[:, 0] * drain(y, structure.law)
    if structure.offset:
        rate += coefficients[:, 2] * exchange(y, structure.law, structure.offset)
    return rate


def nominal(law: str) -> Vector:
    # Loss rate, command gain, exchange rate. Units follow the plant law.
    return np.array([4.30, 3.75, 2.7] if law == "linear" else [1.22, 2.05, 1.30])


def held_input_step(
    y: Vector, u: Vector, structure: Structure, coefficients: Vector, dt: float = DT
) -> Vector:
    rate = derivative(y, u, structure, coefficients)
    mid = y + (0.5 * dt) * rate
    return y + dt * derivative(mid, u, structure, coefficients)
