import numpy as np
import pytest

from frustration_es.analysis.uncertainty import trajectory_mean_interval


def test_bootstrap_uses_whole_trajectory_statistics_and_is_seeded():
    values = [-0.4, -0.2, 0, 0.1, 0.2]
    first = trajectory_mean_interval(values, seed=31)
    assert first == trajectory_mean_interval(values, seed=31)
    assert first["n_trajectories"] == 5
    assert first["interval"][0] < first["mean"] < first["interval"][1]
    assert first["resampling_unit"] == "trajectory"
    assert trajectory_mean_interval(values[:2])["interval"] is None
    with pytest.raises(ValueError):
        trajectory_mean_interval([0.2, np.nan, 0.3])
