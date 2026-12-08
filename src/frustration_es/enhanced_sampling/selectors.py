"""Deterministic Strategy pattern for allocation; each selection retains lineage."""

from dataclasses import asdict, dataclass
from typing import Protocol

import numpy as np
from scipy.spatial import cKDTree


@dataclass
class Candidate:
    trajectory: str
    frame: int
    features: np.ndarray
    frustration: float
    uncertainty: float | None = None


@dataclass
class Selection:
    source_trajectory: str
    source_frame: int
    score: float
    rank: int
    strategy: str
    round_number: int
    seed: int

    def to_dict(self):
        return asdict(self)


class CandidateSelector(Protocol):
    def score(self, candidates: list[Candidate]) -> np.ndarray: ...
    def select(
        self, candidates: list[Candidate], n_select: int, round_number=0
    ) -> list[Selection]: ...


class Selector:
    name = "base"

    def __init__(self, seed=0, min_distance=0.0, max_per_trajectory=1):
        self.seed, self.min_distance, self.max_per_trajectory = (
            seed,
            min_distance,
            max_per_trajectory,
        )

    def select(self, candidates, n_select, round_number=0):
        if n_select < 1 or n_select > len(candidates):
            raise ValueError("selection count exceeds eligible candidates")
        scores = self.score(candidates)
        if not np.isfinite(scores).all():
            raise ValueError("candidate scores must be finite")
        chosen, counts, seen = [], {}, set()
        # Stable sorting plus deterministic pool order resolves ties reproducibly.
        for i in np.argsort(-scores, kind="stable"):
            item = candidates[i]
            identity = (item.trajectory, item.frame)
            if identity in seen or counts.get(item.trajectory, 0) >= self.max_per_trajectory:
                continue
            if any(
                np.linalg.norm(item.features - candidates[j].features) < self.min_distance
                for j in chosen
            ):
                continue
            chosen.append(i)
            seen.add(identity)
            counts[item.trajectory] = counts.get(item.trajectory, 0) + 1
            if len(chosen) == n_select:
                break
        if len(chosen) != n_select:
            raise ValueError("ancestry/diversity constraints leave too few eligible candidates")
        return [
            Selection(
                candidates[i].trajectory,
                candidates[i].frame,
                float(scores[i]),
                rank,
                self.name,
                round_number,
                self.seed,
            )
            for rank, i in enumerate(chosen, 1)
        ]


class RandomSelector(Selector):
    name = "random"

    def score(self, candidates):
        return np.random.default_rng(self.seed).random(len(candidates))


class NoveltySelector(Selector):
    name = "novelty"

    def score(self, candidates):
        if len(candidates) == 1:
            return np.zeros(1)
        features = np.array([item.features for item in candidates])
        return cKDTree(features).query(features, k=min(6, len(features)))[0][:, -1]


class FrustrationSelector(Selector):
    name = "frustration"

    def score(self, candidates):
        return np.array([item.frustration for item in candidates])


class UncertaintySelector(Selector):
    name = "uncertainty"

    def score(self, candidates):
        if any(item.uncertainty is None for item in candidates):
            raise ValueError("uncertainty selection requires supplied model uncertainty")
        return np.array([item.uncertainty for item in candidates])


class FrustrationDiversitySelector(Selector):
    name = "frustration_diversity"

    def __init__(self, *, frustration_weight=1.0, novelty_weight=1.0, **kwargs):
        super().__init__(**kwargs)
        self.frustration_weight = frustration_weight
        self.novelty_weight = novelty_weight

    def score(self, candidates):
        frustration = FrustrationSelector().score(candidates)
        novelty = NoveltySelector().score(candidates)

        def standardize(values):
            return (values - values.mean()) / max(values.std(), 1e-12)

        return self.frustration_weight * standardize(
            frustration
        ) + self.novelty_weight * standardize(novelty)


SELECTORS = {
    cls.name: cls
    for cls in (
        RandomSelector,
        NoveltySelector,
        FrustrationSelector,
        FrustrationDiversitySelector,
        UncertaintySelector,
    )
}
