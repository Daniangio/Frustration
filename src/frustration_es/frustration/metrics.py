"""Vectorized O(T d) diagnostics; output is indexed by forward-window anchor."""

from typing import ClassVar, Protocol

import numpy as np


class FrustrationMetric(Protocol):
    name: str

    def compute(self, features, times_ps, horizon_ps) -> np.ndarray: ...


def window_steps(features, times, horizon):
    features, times = np.asarray(features), np.asarray(times)
    if features.ndim != 2 or len(features) != len(times) or len(times) < 3:
        raise ValueError("expected features [frames, dimensions] and matching times")
    if not np.isfinite(features).all() or not np.isfinite(times).all():
        raise ValueError("features and times must be finite")
    dt = np.diff(times)
    if dt[0] <= 0 or not np.allclose(dt, dt[0], rtol=1e-5, atol=1e-9):
        raise ValueError("metrics require uniform, increasing time intervals")
    ratio = horizon / dt[0]
    if not np.isfinite(ratio) or not np.isclose(ratio, round(ratio)) or round(ratio) < 2:
        raise ValueError("horizon must span >=2 complete saved intervals")
    steps = round(ratio)
    if steps >= len(features):
        raise ValueError("trajectory is shorter than the requested horizon")
    return steps


def moving_sum(values, length):
    sums = np.concatenate(([0.0], np.cumsum(values)))
    return sums[length:] - sums[:-length]


class PathEfficiencyFrustration:
    """1 - net displacement/path length; stationary windows are undefined (NaN).

    This geometric diagnostic alone does not identify physical kinetic traps.
    """

    name = "path"
    required_history = 0
    required_future = "horizon_ps"
    normalization = "raw"
    metadata: ClassVar[dict] = {"range": [0, 1], "stationary": "NaN"}

    def __init__(self, epsilon=1e-12):
        self.epsilon = epsilon

    def compute(self, features, times_ps, horizon_ps):
        z = np.asarray(features)
        steps = window_steps(z, times_ps, horizon_ps)
        length = moving_sum(np.linalg.norm(np.diff(z, axis=0), axis=1), steps)
        displacement = np.linalg.norm(z[steps:] - z[:-steps], axis=1)
        score = np.full_like(length, np.nan)
        np.divide(displacement, length, out=score, where=length > self.epsilon)
        return np.clip(1 - score, 0, 1)


class DirectionalReversalFrustration(PathEfficiencyFrustration):
    """Mean (1 - cosine)/2 for adjacent nonzero displacement pairs.

    Zero-length steps have no direction and are excluded; all-stationary is NaN.
    """

    name = "reversal"

    def compute(self, features, times_ps, horizon_ps):
        z = np.asarray(features)
        steps = window_steps(z, times_ps, horizon_ps)
        delta = np.diff(z, axis=0)
        lengths = np.linalg.norm(delta, axis=1)
        valid = (lengths[:-1] > self.epsilon) & (lengths[1:] > self.epsilon)
        cosine = np.zeros(len(valid))
        np.divide(
            np.sum(delta[:-1] * delta[1:], axis=1),
            lengths[:-1] * lengths[1:],
            out=cosine,
            where=valid,
        )
        values = np.where(valid, (1 - np.clip(cosine, -1, 1)) / 2, 0)
        counts = moving_sum(valid.astype(float), steps - 1)
        result = np.full_like(counts, np.nan)
        np.divide(moving_sum(values, steps - 1), counts, out=result, where=counts > 0)
        return result
