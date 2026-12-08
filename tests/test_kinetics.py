import numpy as np

from frustration_es.kinetics.msm import committor, estimate_msm, mfpt, transition_counts


def test_no_cross_trajectory_transitions():
    counts = transition_counts([np.array([0, 0]), np.array([1, 1])], 2)
    np.testing.assert_array_equal(counts, np.eye(2))


def test_analytical_committor_and_mfpt():
    transition = np.array([[0.5, 0.5, 0], [0.25, 0.5, 0.25], [0, 0.5, 0.5]])
    np.testing.assert_allclose(committor(transition, [0], [2]), [0, 0.5, 1])
    np.testing.assert_allclose(mfpt(transition, [2], 1), [8, 6, 0])


def test_disconnected_states_are_excluded():
    active, transition = estimate_msm(np.array([[5, 2, 0], [2, 5, 0], [0, 0, 0]]))
    np.testing.assert_array_equal(active, [0, 1])
    np.testing.assert_allclose(transition.sum(axis=1), 1)
