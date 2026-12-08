"""Local direction families, preserving multiple axes and their signed candidates."""

import numpy as np


def cluster_directions(directions, threshold=0.9):
    """Greedy projective cosine clusters (u and -u share an axis), per configuration."""
    x = np.asarray(directions, dtype=float)
    if x.ndim != 2 or not np.isfinite(x).all() or not 0 < threshold <= 1:
        raise ValueError("finite directions and cosine threshold in (0,1] required")
    norms = np.linalg.norm(x, axis=1)
    if np.any(norms < 1e-12):
        raise ValueError("zero directions cannot be clustered")
    x = x / norms[:, None]
    centers, labels = [], []
    for direction in x:
        overlap = np.abs(np.asarray(centers) @ direction) if centers else np.array([])
        if len(overlap) and overlap.max() >= threshold:
            labels.append(int(overlap.argmax()))
        else:
            labels.append(len(centers))
            centers.append(direction)
    return np.asarray(labels)
