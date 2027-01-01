"""Deterministic demonstration retrieval with optional state-based phase changes."""

from dataclasses import dataclass

import numpy as np

from .demos import Demonstration
from .model import TASKS

MODES = ("zero", "scheduled", "feedback", "phase")


def phase_of(task: str, observation: np.ndarray, tick: int) -> str:
    if task == "pen":
        if observation[26] < 0.075:
            return "dropped"
        if tick < 20:
            return "secure"
        aligned = observation[33:36] @ observation[36:39] > 0.95
        close = np.linalg.norm(observation[39:42]) < 0.075
        return "hold" if aligned and close else "turn"
    if task == "door":
        if observation[28] > 0.18:
            return "swing"
        return "latch" if np.linalg.norm(observation[35:38]) < 0.10 else "approach"
    if task == "hammer":
        if observation[38] > 0.105:
            return "lifted"
        return "grasp" if np.linalg.norm(observation[33:36] - observation[36:39]) < 0.12 else "approach"
    if np.linalg.norm(observation[36:39]) < 0.065:
        return "place"
    return "carry" if np.linalg.norm(observation[30:33]) < 0.085 else "approach"


def feature_scales(task: str, observations: np.ndarray) -> np.ndarray:
    span = np.percentile(observations, 90, axis=0) - np.percentile(observations, 10, axis=0)
    scale = 1.0 / np.maximum(span, 0.025)
    if task == "pen":
        scale[:24] *= 0.55
        scale[27:33] *= 0.12
        scale[39:45] = 0
    if task == "door":
        scale[-1] = 0
    if task == "hammer":
        scale[27:33] *= 0.15
        scale[-1] *= 0.15
    return scale


@dataclass(frozen=True)
class Recipe:
    neighbors: int = 5
    tracking_gain: float = 0.18
    time_weight: float = 0.8
    confirm_ticks: int = 3

    def __post_init__(self) -> None:
        if (
            type(self.neighbors) is not int
            or not 1 <= self.neighbors <= 24
            or not 0.0 <= self.tracking_gain <= 0.8
            or not 0.0 <= self.time_weight <= 5.0
            or type(self.confirm_ticks) is not int
            or not 1 <= self.confirm_ticks <= 12
        ):
            raise ValueError("Invalid ADROIT controller recipe")


@dataclass(frozen=True)
class FrameBank:
    features: np.ndarray
    squared_norms: np.ndarray
    actions: np.ndarray
    joints: np.ndarray
    times: np.ndarray

    @classmethod
    def build(cls, features, actions, joints, times, mask):
        vectors = np.ascontiguousarray(features[mask])
        return cls(vectors, np.einsum("ij,ij->i", vectors, vectors), actions[mask], joints[mask], times[mask])


class Experience:
    def __init__(self, task: str, episodes: list[Demonstration]):
        self.task = task
        self.episodes = episodes
        states = np.concatenate([episode.observations[:-1] for episode in episodes])
        commands = np.concatenate([episode.actions for episode in episodes])
        times = (
            np.concatenate([np.arange(len(episode.actions), dtype=np.float32) for episode in episodes]) / 200
        )
        phase_names = np.concatenate(
            [
                [phase_of(task, state, tick) for tick, state in enumerate(episode.observations[:-1])]
                for episode in episodes
            ]
        )
        self.center = np.mean(states, axis=0)
        self.scale = feature_scales(task, states)
        features = np.asarray((states - self.center) * self.scale, dtype=np.float32)
        width = TASKS[task].nu - int(task == "door")
        self.joint_offset = int(task == "door")
        joints = np.asarray(states[:, :width], dtype=np.float32)
        all_rows = np.ones(len(features), dtype=bool)
        self.bank = FrameBank.build(features, commands, joints, times, all_rows)
        self.phases = {
            name: FrameBank.build(features, commands, joints, times, phase_names == name)
            for name in sorted(set(phase_names.tolist()))
        }
        self.initial = (
            np.array([episode.observations[0] for episode in episodes]) - self.center
        ) * self.scale
        self.zero = np.zeros(TASKS[task].nu, dtype=np.float32)


class Controller:
    def __init__(self, experience: Experience, mode: str, recipe: Recipe, ranges: np.ndarray):
        self.experience = experience
        self.mode = mode
        self.recipe = recipe
        self.inverse_range = 1.0 / ranges[experience.joint_offset :]
        self.reference: Demonstration | None = None
        self.phase: str | None = None
        self.pending_phase: str | None = None
        self.pending_ticks = 0
        self.switches = 0

    def _phase_bank(self, observation: np.ndarray, tick: int) -> FrameBank:
        candidate = phase_of(self.experience.task, observation, tick)
        self.pending_ticks = self.pending_ticks + 1 if candidate == self.pending_phase else 1
        self.pending_phase = candidate
        if self.phase is None or self.pending_ticks >= self.recipe.confirm_ticks:
            if self.phase is not None and self.phase != candidate:
                self.switches += 1
            self.phase = candidate
        return self.experience.phases.get(self.phase, self.experience.bank)

    def act(self, observation: np.ndarray, tick: int) -> np.ndarray:
        memory = self.experience
        if self.mode == "zero":
            return memory.zero
        normalized = np.asarray((observation - memory.center) * memory.scale, dtype=np.float32)
        if self.mode == "scheduled":
            if self.reference is None:
                distance = np.linalg.norm(memory.initial - normalized, axis=1)
                self.reference = memory.episodes[int(np.argmin(distance))]
            return self.reference.actions[min(tick, len(self.reference.actions) - 1)]
        bank = self._phase_bank(observation, tick) if self.mode == "phase" else memory.bank
        distance = (
            bank.squared_norms
            - 2 * (bank.features @ normalized)
            + self.recipe.time_weight * (bank.times - tick / 200) ** 2
        )
        nearest = np.argpartition(distance, min(self.recipe.neighbors, len(distance)) - 1)[
            : self.recipe.neighbors
        ]
        weight = np.exp(-(distance[nearest] - distance[nearest].min()) * 1.4)
        weight /= weight.sum()
        action = weight @ bank.actions[nearest]
        if self.recipe.tracking_gain:
            reference = weight @ bank.joints[nearest]
            correction = (
                self.recipe.tracking_gain * self.inverse_range * (reference - observation[: len(reference)])
            )
            action[memory.joint_offset :] += correction
        return np.clip(action, -1, 1)
