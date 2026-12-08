"""Whole-trajectory resampling; correlated MD frames are never bootstrap units."""

import numpy as np


def trajectory_mean_interval(values, *, repeats=2000, seed=719, confidence=0.95):
    """Percentile bootstrap for the mean of per-trajectory statistics.

    Conditional on fixed discovery models and protocol. Few replicas give limited
    interval reliability; this is not an interval over independently sampled frames.
    Undefined replica statistics must be reported rather than silently dropped.
    """
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("one finite statistic per independent trajectory is required")
    if repeats < 1 or not 0 < confidence < 1:
        raise ValueError("positive repeats and a confidence level in (0,1) required")
    result = {
        "mean": float(values.mean()),
        "n_trajectories": len(values),
        "per_trajectory": values.tolist(),
        "resampling_unit": "trajectory",
        "conditional_on": "fixed discovery model and core definitions",
        "interval": None,
        "confidence": confidence,
    }
    if len(values) >= 3:
        rng = np.random.default_rng(seed)
        draws = rng.choice(values, size=(repeats, len(values)), replace=True).mean(axis=1)
        result["interval"] = np.quantile(
            draws, [(1 - confidence) / 2, (1 + confidence) / 2]
        ).tolist()
    else:
        result["limitation"] = (
            "Fewer than three independent trajectories; no bootstrap interval reported."
        )
    return result
