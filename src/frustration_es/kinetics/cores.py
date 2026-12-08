"""Trajectory-local basin transition counts, paths and censored passages.

Basin definitions are supplied by high-dimensional DADAPy clustering.
"""

import numpy as np


def last_visited_core(membership):
    """Forward-fill observed core visits; pre-first-visit frames stay unassigned."""
    membership = np.asarray(membership, dtype=int)
    indices = np.maximum.accumulate(np.where(membership >= 0, np.arange(len(membership)), -1))
    result = np.full(len(membership), -1, dtype=int)
    valid = indices >= 0
    result[valid] = membership[indices[valid]]
    return result


def core_transition_counts(trajectories, n_cores, lag):
    if lag < 1:
        raise ValueError("lag must be positive")
    counts = np.zeros((n_cores, n_cores), dtype=int)
    for states in trajectories:
        states = np.asarray(states)
        source, target = states[:-lag], states[lag:]
        valid = (source >= 0) & (target >= 0)
        np.add.at(counts, (source[valid], target[valid]), 1)
    return counts


def committed_transition_events(membership):
    """Count switches between distinct observed cores; skip unassigned excursions."""
    visited = np.asarray(membership)
    visited = visited[visited >= 0]
    if len(visited) < 2:
        return 0
    return int(np.count_nonzero(np.diff(visited)))


def transition_path_frames(membership):
    """Completed inter-core excursions only; tails without both core visits are censored.

    Positive frames are outside all cores between the last source-core frame and
    the first different target-core entry. Same-core excursions are eligible
    negatives. Intended exclusively for independent reference analysis.
    """
    membership = np.asarray(membership)
    positive, eligible = np.zeros(len(membership), bool), np.zeros(len(membership), bool)
    visits = np.flatnonzero(membership >= 0)
    if not len(visits):
        return positive, eligible
    eligible[visits[0] : visits[-1] + 1] = True
    previous = visits[0]
    for frame in visits[1:]:
        if membership[frame] != membership[previous]:
            positive[previous + 1 : frame] = True
        previous = frame
    return positive, eligible


def slow_core_partition(transition):
    """Exploratory split from the slowest nontrivial real right eigenvector.

    Split midway between its extremes and orient so core zero maps to basin zero.
    This transparent coarse-graining is not a validated metastability guarantee.
    """
    transition = np.asarray(transition)
    if not np.isfinite(transition).all() or not np.allclose(transition.sum(axis=1), 1):
        raise ValueError("finite row-stochastic matrix required")
    eigenvalues, vectors = np.linalg.eig(transition)
    indices = [
        i
        for i, value in enumerate(eigenvalues)
        if abs(value.imag) < 1e-8 and 0 < value.real < 1 - 1e-8
    ]
    if not indices:
        raise ValueError("no identifiable nontrivial slow mode")
    index = max(indices, key=lambda i: eigenvalues[i].real)
    vector = vectors[:, index].real
    partition = (vector > (vector.min() + vector.max()) / 2).astype(int)
    if partition[0] != 0:
        partition = 1 - partition
    return partition, float(eigenvalues[index].real)


def first_passages(membership, times_ps, source, target):
    """Nonoverlapping source-entry→target-entry durations with final right censoring.

    Starts are first core entries, not equilibrium-conditioned configurations;
    these samples do not by themselves identify equilibrium basin MFPTs.
    """
    membership, times = np.asarray(membership), np.asarray(times_ps)
    if source == target or len(times) != len(membership) or np.any(np.diff(times) <= 0):
        raise ValueError("disjoint cores and matching increasing times required")
    durations, observed = [], []
    cursor = 0
    while cursor < len(membership):
        starts = np.flatnonzero(membership[cursor:] == source)
        if not len(starts):
            break
        start = cursor + starts[0]
        targets = np.flatnonzero(membership[start + 1 :] == target)
        if not len(targets):
            durations.append(float(times[-1] - times[start]))
            observed.append(False)
            break
        stop = start + 1 + targets[0]
        durations.append(float(times[stop] - times[start]))
        observed.append(True)
        cursor = stop + 1
    return np.asarray(durations), np.asarray(observed, dtype=bool)


def restricted_mean_passage(durations, observed, cutoff_ps):
    """Kaplan–Meier survival area up to a fixed, data-supported cutoff.

    End-of-trajectory censorship is retained. This estimates a restricted mean,
    not an extrapolated full MFPT. Correlated passages require trajectory resampling.
    """
    durations, observed = np.asarray(durations, dtype=float), np.asarray(observed, dtype=bool)
    if (
        not len(durations)
        or len(durations) != len(observed)
        or not np.isfinite(durations).all()
        or np.any(durations < 0)
        or cutoff_ps <= 0
        or cutoff_ps > durations.max()
    ):
        raise ValueError("cutoff must be positive and within observed follow-up support")
    survival, area, previous = 1.0, 0.0, 0.0
    for time in np.unique(durations[durations <= cutoff_ps]):
        area += survival * (time - previous)
        at_risk = np.count_nonzero(durations >= time)
        events = np.count_nonzero((durations == time) & observed)
        survival *= 1 - events / at_risk
        previous = time
    return float(area + survival * (cutoff_ps - previous))
