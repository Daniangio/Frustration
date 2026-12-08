"""Population comparisons: empirical PMF and effective sample size."""

import numpy as np
from scipy.spatial.distance import jensenshannon


def effective_sample_size(weights):
    weights = np.asarray(weights, dtype=float)
    if not np.isfinite(weights).all() or np.any(weights < 0) or weights.sum() <= 0:
        raise ValueError("finite nonnegative weights with positive sum are required")
    return weights.sum() ** 2 / np.sum(weights**2)


def pmf_from_counts(counts, temperature_K=300):
    """kJ/mol PMF; unobserved bins remain NaN rather than invented pseudocounts."""
    counts = np.asarray(counts, dtype=float)
    if temperature_K <= 0 or np.any(counts < 0) or counts.sum() <= 0:
        raise ValueError("positive temperature and nonnegative populated counts required")
    result = np.full_like(counts, np.nan)
    occupied = counts > 0
    result[occupied] = -0.008314462618 * temperature_K * np.log(counts[occupied] / counts.sum())
    result[occupied] -= np.nanmin(result)
    return result


def population_js_divergence(first, second):
    return float(jensenshannon(first, second) ** 2)
