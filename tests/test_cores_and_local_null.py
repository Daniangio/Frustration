import numpy as np
import pytest

from frustration_es.frustration.local_null import LocalCovarianceNull
from frustration_es.frustration.metrics import PathEfficiencyFrustration
from frustration_es.kinetics.cores import (
    PeriodicCoreModel,
    angular_distance,
    committed_transition_events,
    core_transition_counts,
    first_passages,
    last_visited_core,
    restricted_mean_passage,
)


def test_periodic_cores_join_the_angle_seam():
    rng = np.random.default_rng(4)
    centers = np.radians([[179, -60], [0, 60]])
    angles = np.concatenate([center + rng.normal(scale=0.06, size=(1000, 2)) for center in centers])
    model = PeriodicCoreModel().fit(angles)
    assert len(model.centers) == 2
    seam = np.radians([[179, -60], [-179, -60]])
    assigned = model.assign(seam)
    assert assigned[0] == assigned[1] >= 0
    assert model.assign(np.radians([[90, -120]]))[0] == -1
    assert angular_distance(np.radians([179, 0]), np.radians([-179, 0])) < 0.04


def test_core_counts_do_not_create_cross_trajectory_transitions():
    states = last_visited_core([-1, 0, -1, 0, -1, 1, -1])
    np.testing.assert_array_equal(states, [-1, 0, 0, 0, 0, 1, 1])
    assert committed_transition_events([-1, 0, -1, 0, -1, 1, -1]) == 1
    counts = core_transition_counts([np.array([0, 0]), np.array([1, 1])], 2, 1)
    np.testing.assert_array_equal(counts, np.eye(2))


def test_first_passages_preserve_final_censoring():
    membership = np.array([0, -1, 0, -1, 1, 1, 0, -1, -1])
    duration, observed = first_passages(membership, np.arange(9), 0, 1)
    np.testing.assert_array_equal(duration, [4, 2])
    np.testing.assert_array_equal(observed, [True, False])
    assert restricted_mean_passage([1, 2, 4], [True, True, False], 3) == pytest.approx(2)
    assert restricted_mean_passage([5, 6], [False, False], 4) == pytest.approx(4)
    with pytest.raises(ValueError):
        restricted_mean_passage([1, 2], [True, False], 3)


def test_local_null_preserves_different_local_diffusion_and_flags_extrapolation():
    rng = np.random.default_rng(13)
    # Confined synthetic discovery dynamics with distinct covariance around distant centers.
    trajectories = []
    for center, scales in (([-5, 0], [0.1, 0.01]), ([5, 0], [0.01, 0.1])):
        xyz = np.empty((3000, 2))
        xyz[0] = center
        for i in range(1, len(xyz)):
            xyz[i] = center + 0.5 * (xyz[i - 1] - center) + rng.normal(size=2) * scales
        trajectories.append(xyz)
    model = LocalCovarianceNull(n_clusters=2, seed=4).fit(trajectories)
    eigenvalue_ratios = [
        np.linalg.eigvalsh(m.covariance)[-1] / np.linalg.eigvalsh(m.covariance)[0]
        for m in model.models
    ]
    assert min(eigenvalue_ratios) > 50
    result = model.score(
        np.array([[-5, 0], [5, 0], [50, 50]]),
        np.array([0.5] * 3),
        PathEfficiencyFrustration(),
        5,
        128,
    )
    assert np.isfinite(result["z_score"]).all()
    np.testing.assert_array_equal(result["outside_99pct_training_radius"], [False, False, True])
    assert not any(model.fallback)


def test_core_validation_on_a_known_two_state_process():
    from frustration_es.analysis.kinetic_validation import _ck_error
    from frustration_es.kinetics.msm import estimate_msm, implied_timescales

    rng = np.random.default_rng(92)
    trajectories = []
    for _ in range(4):
        states = np.zeros(30000, dtype=int)
        for i in range(1, len(states)):
            states[i] = 1 - states[i - 1] if rng.random() < 0.02 else states[i - 1]
        trajectories.append(states)
    active, transition = estimate_msm(core_transition_counts(trajectories, 2, 5))
    np.testing.assert_array_equal(active, [0, 1])
    expected_time = -1 / np.log(0.96)
    assert abs(implied_timescales(transition, 5)[0] / expected_time - 1) < 0.1
    assert _ck_error(transition @ transition, core_transition_counts(trajectories, 2, 10)) < 0.02


def test_mean_reverting_null_explains_a_confined_ou_process():
    from frustration_es.frustration.local_dynamics import LocalGaussianDynamicsNull

    rng = np.random.default_rng(51)
    training = np.empty((15000, 1))
    training[0] = 0
    for i in range(1, len(training)):
        training[i] = 0.8 * training[i - 1] + rng.normal(scale=0.1)
    model = LocalGaussianDynamicsNull(n_clusters=1, seed=42).fit([training])
    windows = np.empty((1500, 21, 1))
    windows[:, 0, 0] = rng.normal(scale=0.1 / np.sqrt(1 - 0.8**2), size=1500)
    for i in range(20):
        windows[:, i + 1, 0] = 0.8 * windows[:, i, 0] + rng.normal(scale=0.1, size=1500)
    metric = PathEfficiencyFrustration()
    raw = np.array([metric.compute(z, np.arange(21), 20)[0] for z in windows])
    result = model.score(windows[:, 0], raw, metric, 20, n_samples=2048)
    assert abs(result["z_score"].mean()) < 0.15
    assert 0.85 < result["z_score"].std() < 1.15
    assert not model.stabilized[0]
