"""Interventions and fixed-step, normalized physical plant simulations."""

from dataclasses import dataclass

import numpy as np

from .model import DT, MAX_DELAY, Structure, Vector, held_input_step, nominal

EVENT_STEP = 220
EPISODE_STEPS = 600


@dataclass(frozen=True)
class Scenario:
    name: str
    split: str
    law: str
    change: str = "none"
    delay: int = 0
    offset: int = 0
    channels: int = 4
    noise: float = 0.00075
    quiet: bool = False
    link_scale: float = 1.0
    return_after: int | None = None

    @property
    def final_structure(self) -> Structure:
        return Structure(self.law, self.delay, self.offset)

    @property
    def has_phase(self) -> bool:
        return self.delay != 0 or self.offset != 0

    def structure_at(self, k: int, first: int) -> Structure:
        if k < first or (self.return_after is not None and k >= first + self.return_after):
            return Structure(self.law)
        return self.final_structure


SCENARIOS = {
    entry.name: entry
    for entry in (
        Scenario("rc-nominal", "development", "linear"),
        Scenario("rc-drift", "development", "linear", "ramp"),
        Scenario("rc-gain-step", "development", "linear", "gain"),
        Scenario("rc-link", "development", "linear", "shift", offset=1),
        Scenario("rc-lag", "development", "linear", "shift", delay=10),
        Scenario("tank-nominal", "development", "sqrt"),
        Scenario("tank-link", "development", "sqrt", "shift", offset=1),
        Scenario("tank-lag", "development", "sqrt", "shift", delay=5),
        Scenario("rc-impulse", "test", "linear", "impulse", noise=0.00125),
        Scenario("rc-mismatch", "test", "linear", "gain", noise=0.00125),
        Scenario("rc-composed", "test", "linear", "compound", delay=10, offset=1, channels=6),
        Scenario("tank-composed", "test", "sqrt", "compound", delay=10, offset=1, channels=6),
        Scenario("tank-drift", "test", "sqrt", "ramp", noise=0.00125),
        Scenario("tank-impulse", "test", "sqrt", "impulse"),
        Scenario("rc-quiet", "test", "linear", "shift", delay=10, quiet=True),
        Scenario("rc-actuator-loss", "test", "linear", "loss"),
        Scenario("rc-delay-return", "test", "linear", "shift", delay=10, return_after=150),
        Scenario("rc-cross-link-dev", "agent", "linear", "shift", offset=2, channels=6),
        Scenario("rc-cross-link", "agent-test", "linear", "compound", delay=10, offset=2, channels=8),
    )
}


def reference(seconds: float, channels: int, quiet: bool = False) -> Vector:
    if quiet:
        return np.full(channels, 0.36)
    phase = np.arange(channels) * 2.39996323
    return 0.40 + 0.116 * np.sin(1.83 * seconds + phase) + 0.044 * np.sin(3.27 * seconds - phase)


class SimulatedPlant:
    """RC voltage or reservoir height, with commanded input held between ticks."""

    def __init__(self, scenario: Scenario, seed: int, substeps: int = 2):
        rng = np.random.default_rng(seed)
        self.scenario = scenario
        self.event_step = EVENT_STEP + int(rng.integers(-14, 15))
        channels = scenario.channels
        base = nominal(scenario.law)
        self.initial = base * rng.uniform(0.91, 1.09, size=(channels, base.size))
        self.y = np.full(channels, 0.36) if scenario.quiet else reference(0.0, channels)
        self.noise = rng.normal(0.0, scenario.noise, size=(EPISODE_STEPS + 1, channels))
        self.commands = np.zeros((MAX_DELAY + 1, channels))
        self.initial[:, 2] *= scenario.link_scale
        self.substeps = substeps
        self.step_number = 0
        self.structure = Structure(scenario.law)
        self.coefficients = self.initial.copy()

    def measure(self) -> Vector:
        return self.y + self.noise[self.step_number]

    def advance(self, command: Vector) -> None:
        k = self.step_number
        scenario = self.scenario
        self.commands[k % len(self.commands)] = command
        if k >= self.event_step:
            self.structure = scenario.structure_at(k, self.event_step)
            elapsed = (k - self.event_step) * DT
            if scenario.change == "ramp":
                blend = min(elapsed / 3.0, 1.0)
                self.coefficients[:, :2] = self.initial[:, :2] * (1 + blend * np.array([0.36, 0.16]))
            elif scenario.change == "gain":
                self.coefficients[:, :2] = self.initial[:, :2] * np.array([0.78, 0.68])
            elif scenario.change == "compound":
                self.coefficients[:, :2] = self.initial[:, :2] * np.array([0.78, 0.80])
                self.coefficients[:, 2] = self.initial[:, 2] * 1.20
            elif scenario.change == "loss":
                self.coefficients[:, 1] = 0.0
            elif scenario.change == "impulse" and k == self.event_step:
                self.y = np.clip(self.y + 0.15, 0, 1)
        delayed = self.commands[(k - self.structure.delay) % len(self.commands)]
        for _ in range(self.substeps):
            self.y = held_input_step(self.y, delayed, self.structure, self.coefficients, DT / self.substeps)
        self.y = np.clip(self.y, 0.0, 1.0)
        self.step_number += 1
