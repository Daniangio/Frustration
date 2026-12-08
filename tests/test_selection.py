import numpy as np
import pytest

from frustration_es.enhanced_sampling.selectors import (
    Candidate,
    FrustrationSelector,
    RandomSelector,
    UncertaintySelector,
)


def candidates():
    return [Candidate(str(i // 2), i, np.array([float(i), 0]), float(i)) for i in range(10)]


def test_seeded_selection_and_lineage():
    a = RandomSelector(seed=42).select(candidates(), 4)
    b = RandomSelector(seed=42).select(candidates(), 4)
    assert a == b
    assert len({s.source_trajectory for s in a}) == 4
    assert all(s.seed == 42 for s in a)


def test_distance_and_ancestry_constraints():
    selected = FrustrationSelector(min_distance=3).select(candidates(), 3)
    frames = np.array([s.source_frame for s in selected])
    assert np.min(np.abs(frames[:, None] - frames[None, :]) + np.eye(3) * 100) >= 3
    with pytest.raises(ValueError):
        FrustrationSelector(min_distance=100).select(candidates(), 3)


def test_uncertainty_requires_a_real_model_score():
    with pytest.raises(ValueError):
        UncertaintySelector().score(candidates())
