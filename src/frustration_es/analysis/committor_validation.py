"""Evaluation-only dataset splits and censored first-hit statistics."""

import numpy as np
from scipy.stats import norm


def pretransition_prefix(states):
    """External blind split: stop BEFORE first departure from the initial ADP basin.

    This conservative split uses evaluation labels outside candidate generation.
    No transition-bearing increment is supplied to the discovery estimator.
    """
    states = np.asarray(states)
    if not len(states):
        return 0
    departures = np.flatnonzero(states != states[0])
    return int(departures[0]) if len(departures) else len(states)


def first_hit(states, basin_a, basin_b):
    for frame, state in enumerate(states):
        if state in basin_a:
            return "A", frame
        if state in basin_b:
            return "B", frame
    return "censored", None


def shooting_statistics(outcomes):
    """Unresolved shots bound q; never discard censoring or rename it basin A."""
    n = len(outcomes)
    if not n or set(outcomes) - {"A", "B", "censored"}:
        raise ValueError("at least one shot with A/B/censored outcome required")
    b, censored = outcomes.count("B"), outcomes.count("censored")
    probability = b / n
    z = norm.ppf(0.975)
    denom = 1 + z * z / n
    middle = (probability + z * z / (2 * n)) / denom
    half = z * np.sqrt(probability * (1 - probability) / n + z * z / (4 * n * n)) / denom
    return {
        "n_shots": n,
        "n_A": outcomes.count("A"),
        "n_B": b,
        "n_censored": censored,
        "q_lower": probability,
        "q_upper": (b + censored) / n,
        "q_estimate": probability if not censored else None,
        "binomial_standard_error": float(np.sqrt(probability * (1 - probability) / n))
        if not censored
        else None,
        "wilson_interval": [float(max(0, middle - half)), float(min(1, middle + half))]
        if not censored
        else None,
    }
