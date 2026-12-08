"""Small transparent count-based MSM for diagnostics, not validated rate inference."""

import numpy as np
from scipy.sparse.csgraph import connected_components


def assign_periodic_grid(phi_psi, bins=12):
    angles = (np.asarray(phi_psi) + np.pi) % (2 * np.pi)
    indices = np.floor(angles / (2 * np.pi) * bins).astype(int)
    return indices[:, 0] * bins + indices[:, 1]


def transition_counts(trajectories, n_states, lag=1):
    """Count within each trajectory; never introduce transitions across boundaries."""
    if lag < 1:
        raise ValueError("lag must be positive")
    counts = np.zeros((n_states, n_states), dtype=np.int64)
    for states in trajectories:
        states = np.asarray(states, dtype=int)
        if np.any(states < 0) or np.any(states >= n_states):
            raise ValueError("state index out of bounds")
        np.add.at(counts, (states[:-lag], states[lag:]), 1)
    return counts


def estimate_msm(counts):
    """Fit unsmoothed MLE on largest strongly connected observed component.

    Unvisited/disconnected states are excluded, rather than assigned fake kinetics.
    """
    counts = np.asarray(counts)
    _, labels = connected_components(counts > 0, directed=True, connection="strong")
    observed = counts.sum(axis=0) + counts.sum(axis=1) > 0
    if not observed.any():
        raise ValueError("no transitions available")
    candidates = [np.flatnonzero((labels == label) & observed) for label in np.unique(labels)]
    active = max(candidates, key=lambda x: (len(x), counts[np.ix_(x, x)].sum()))
    sub = counts[np.ix_(active, active)].astype(float)
    totals = sub.sum(axis=1, keepdims=True)
    if np.any(totals == 0):
        raise ValueError("no recurrent observed component")
    return active, sub / totals


def implied_timescales(transition, lag_ps):
    eigenvalues = np.linalg.eigvals(transition)
    valid = [float(v.real) for v in eigenvalues if abs(v.imag) < 1e-8 and 0 < v.real < 1 - 1e-8]
    return sorted([-lag_ps / np.log(v) for v in valid], reverse=True)


def committor(transition, basin_a, basin_b):
    """Solve q=Pq with q(A)=0, q(B)=1; basins use active-state indices."""
    a, b = np.asarray(basin_a, dtype=int), np.asarray(basin_b, dtype=int)
    if not len(a) or not len(b) or np.intersect1d(a, b).size:
        raise ValueError("nonempty disjoint basins are required")
    if np.any(np.concatenate((a, b)) < 0) or np.any(np.concatenate((a, b)) >= len(transition)):
        raise ValueError("basin outside transition matrix")
    interior = np.setdiff1d(np.arange(len(transition)), np.concatenate((a, b)))
    q = np.zeros(len(transition))
    q[b] = 1
    q[interior] = np.linalg.solve(
        np.eye(len(interior)) - transition[np.ix_(interior, interior)],
        transition[np.ix_(interior, b)].sum(axis=1),
    )
    return q


def mfpt(transition, target, lag_ps):
    """Mean first passage times in ps on a connected discrete reference model."""
    if not len(target):
        raise ValueError("target basin is required")
    interior = np.setdiff1d(np.arange(len(transition)), target)
    result = np.zeros(len(transition))
    result[interior] = np.linalg.solve(
        np.eye(len(interior)) - transition[np.ix_(interior, interior)],
        np.full(len(interior), lag_ps),
    )
    return result
