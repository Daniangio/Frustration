"""Deterministic target-free strategies; no kinetic reference imports or labels."""

import hashlib
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from frustration_es.directional.direction_scores import passive_scores
from frustration_es.directional.local_geometry import normalize_internal


@dataclass
class DirectionCandidate:
    run: str
    frame: int
    direction: np.ndarray
    source: str
    passive_score: float
    metadata: dict


class DirectionGenerator(Protocol):
    name: str

    def generate(self, features, index, context) -> list[DirectionCandidate]: ...


def _candidate(vector, source, index, context, metadata=None, canonical=False):
    direction = normalize_internal(vector, context["position"].reshape(-1, 3))
    if direction is None:
        return None
    if canonical and direction[np.argmax(np.abs(direction))] < 0:
        direction = -direction
    scores = passive_scores(direction, context["local"], context["horizon_ps"])
    return DirectionCandidate(
        context["run"],
        index,
        direction,
        source,
        scores["passive_score"],
        {**scores, **(metadata or {})},
    )


class RecentPersistenceGenerator:
    name = "recent_persistence"

    def generate(self, features, index, context):
        result = []
        for horizon in context["settings"].history_ps:
            steps = round(horizon / context["dt"])
            if steps < 1 or index < steps:
                continue
            # Only [t-K,t]; never an increment ending after the current anchor.
            offsets = features[index] - features[index - steps : index]
            weights = np.linspace(1, 2, steps)
            candidate = _candidate(
                weights @ offsets, self.name, index, context, {"history_ps": horizon}
            )
            if candidate:
                result.append(candidate)
        return result


class LocalCovarianceGenerator:
    name, matrix = "local_covariance", "covariance"

    def generate(self, features, index, context):
        values, vectors = np.linalg.eigh(context["local"][self.matrix])
        ordering = np.argsort(np.abs(values)) if self.matrix == "stability" else np.argsort(-values)
        result = []
        for i in ordering:
            candidate = _candidate(
                vectors[:, i],
                self.name,
                index,
                context,
                {"eigenvalue": float(values[i])},
                canonical=True,
            )
            if candidate:
                result.append(candidate)
            if len(result) == context["settings"].n_directions:
                break
        return result


class LocalDriftGenerator(LocalCovarianceGenerator):
    name, matrix = "local_drift", "stability"


class LocalDiffusionGenerator(LocalCovarianceGenerator):
    name, matrix = "local_diffusion", "diffusion"


class RandomDirectionGenerator:
    name = "random"

    def generate(self, features, index, context):
        identity = hashlib.sha256(f"{context['run']}:{index}".encode()).digest()
        rng = np.random.default_rng(
            np.random.SeedSequence(
                [context["settings"].seed, int.from_bytes(identity[:4], "little")]
            )
        )
        result, basis = [], []
        for _ in range(context["position"].size * 2):
            vector = rng.normal(size=context["position"].size)
            vector = normalize_internal(vector, context["position"].reshape(-1, 3))
            if vector is None:
                continue
            for previous in basis:
                vector -= (vector @ previous) * previous
            norm = np.linalg.norm(vector)
            if norm < 1e-8:
                continue
            vector /= norm
            candidate = _candidate(vector, self.name, index, context)
            if candidate:
                result.append(candidate)
                basis.append(candidate.direction)
            if len(result) >= context["settings"].random_directions:
                break
        return result


GENERATORS = {
    g.name: g
    for g in (
        RecentPersistenceGenerator,
        LocalCovarianceGenerator,
        LocalDriftGenerator,
        LocalDiffusionGenerator,
        RandomDirectionGenerator,
    )
}
