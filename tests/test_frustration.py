import numpy as np
import pytest

from frustration_es.frustration.metrics import (
    DirectionalReversalFrustration,
    PathEfficiencyFrustration,
)
from frustration_es.frustration.null_models import CorrelatedGaussianNull, null_zscore


def test_straight_and_reversal():
    times = np.arange(21)
    straight = times[:, None].astype(float)
    reversing = (times % 2)[:, None].astype(float)
    assert np.max(PathEfficiencyFrustration().compute(straight, times, 10)) < 1e-10
    assert np.min(PathEfficiencyFrustration().compute(reversing, times, 10)) > 0.99
    assert np.min(DirectionalReversalFrustration().compute(reversing, times, 10)) > 0.99


def test_stationary_is_undefined():
    for metric in (PathEfficiencyFrustration(), DirectionalReversalFrustration()):
        assert np.isnan(metric.compute(np.zeros((10, 3)), np.arange(10), 4)).all()


def test_reject_irregular_time_and_short_horizon():
    metric = PathEfficiencyFrustration()
    for times, horizon in (([0, 1, 3, 4], 2), ([0, 1, 2, 3], 1), ([0, 1, 2, 3], 2.5)):
        with pytest.raises(ValueError):
            metric.compute(np.ones((4, 3)), times, horizon)


@pytest.mark.parametrize("rho", [0, 0.5])
def test_independent_null_sample_is_centered(rho):
    metric = PathEfficiencyFrustration()
    mean, std = CorrelatedGaussianNull(rho, 11).calibrate(metric, 10, 6, 2000)
    heldout = CorrelatedGaussianNull(rho, 42).sample(2000, 10, 6)
    values = [metric.compute(z, np.arange(11), 10)[0] for z in heldout]
    zscores = null_zscore(values, mean, std)
    assert abs(zscores.mean()) < 0.1
    assert 0.9 < zscores.std() < 1.1


def test_vectorized_matches_direct_formula():
    z = np.random.default_rng(2).normal(size=(200, 5)).cumsum(axis=0)
    expected = []
    for i in range(190):
        window = z[i : i + 11]
        expected.append(
            1
            - np.linalg.norm(window[-1] - window[0])
            / np.linalg.norm(np.diff(window, axis=0), axis=1).sum()
        )
    np.testing.assert_allclose(PathEfficiencyFrustration().compute(z, np.arange(200), 10), expected)
