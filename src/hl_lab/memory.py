"""A bounded experience archive storing fit summaries and their provenance."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .identifier import Fit
from .model import Structure, Vector, nominal

CAPACITY = 8


@dataclass(frozen=True)
class Experience:
    structure: Structure
    coefficients: tuple[float, ...]
    residual: float
    trial: str

    def __post_init__(self) -> None:
        if len(self.coefficients) != self.structure.size or not np.isfinite(self.coefficients).all():
            raise ValueError("invalid experience coefficients")
        if not np.isfinite(self.residual) or self.residual < 0 or not self.trial:
            raise ValueError("invalid experience provenance or residual")

    @classmethod
    def from_fit(cls, fit: Fit, trial: str) -> "Experience":
        return cls(fit.structure, tuple(np.median(fit.coefficients, axis=0)), fit.residual, trial)


class Archive:
    def __init__(self, experiences: tuple[Experience, ...] = ()):
        buckets: dict[Structure, list[Experience]] = {}
        for experience in sorted(experiences, key=lambda item: (item.structure, item.trial)):
            items = buckets.setdefault(experience.structure, [])
            if any(item.trial == experience.trial for item in items):
                raise ValueError("duplicate trial in archive")
            if len(items) >= CAPACITY:
                raise ValueError("archive capacity exceeded")
            items.append(experience)
        self.records = tuple(item for items in buckets.values() for item in items)
        self.buckets = {structure: tuple(items) for structure, items in buckets.items()}

    @classmethod
    def compact(cls, examples: list[Experience]) -> "Archive":
        bins: dict[Structure, list[Experience]] = {}
        for item in examples:
            bins.setdefault(item.structure, []).append(item)
        retained = []
        for structure, items in bins.items():
            items.sort(key=lambda item: (item.residual, item.trial))
            points = (
                np.asarray([item.coefficients for item in items]) / nominal(structure.law)[: structure.size]
            )
            distances = np.full(len(items), np.inf)
            for _ in range(min(CAPACITY, len(items))):
                index = int(np.argmax(distances))
                retained.append(items[index])
                distances = np.minimum(distances, np.linalg.norm(points - points[index], axis=1))
                distances[index] = -1.0
        return cls(tuple(retained))

    def structures(self, law: str) -> set[Structure]:
        return {structure for structure in self.buckets if structure.law == law}

    def prior(self, structure: Structure, context: Vector, compose: bool) -> Vector:
        fallback = nominal(structure.law)[: structure.size]
        if not compose:
            items = self.buckets.get(structure, ())
            return self._retrieve(items, context, fallback)
        # A transfer link is reusable across input delays. The plant loss and gain
        # are retrieved independently from uncoupled experiments when available.
        base = self.buckets.get(Structure(structure.law), ())
        prior = self._retrieve(base, context, fallback[:2])
        if not structure.offset:
            return prior
        linked = self.buckets.get(Structure(structure.law, offset=structure.offset), ())
        return np.append(prior, self._retrieve(linked, context, fallback)[2])

    @staticmethod
    def _retrieve(items: tuple[Experience, ...], context: Vector, fallback: Vector) -> Vector:
        if not items:
            return fallback
        nearest = sorted(
            items,
            key=lambda item: np.linalg.norm((np.asarray(item.coefficients[:2]) - context[:2]) / fallback[:2]),
        )[:3]
        return np.median([item.coefficients[: len(fallback)] for item in nearest], axis=0)

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({"version": 1, "experiences": [asdict(item) for item in self.records]}, indent=2)
            + "\n"
        )

    @classmethod
    def read(cls, path: Path) -> "Archive":
        data = json.loads(path.read_text())
        if data.get("version") != 1:
            raise ValueError("unsupported archive version")
        return cls(
            tuple(
                Experience(
                    Structure(**item["structure"]),
                    tuple(item["coefficients"]),
                    item["residual"],
                    item["trial"],
                )
                for item in data["experiences"]
            )
        )
