"""Neutral passive scores: expected signed progress under local affine drift."""

import numpy as np


def passive_scores(direction, local, horizon_ps):
    projected = float(direction @ local["drift"] * horizon_ps)
    return {
        "passive_score": abs(projected),
        "signed_drift_progress_nm": projected,
        "fluctuation_scale_nm": float(np.sqrt(direction @ local["covariance"] @ direction)),
        "diffusion_nm2_per_ps": float(direction @ local["diffusion"] @ direction),
        "restoring_rate_per_ps": float(direction @ local["stability"] @ direction),
    }
