import numpy as np

from frustration_es.kinetics.cores import transition_path_frames


def test_transition_paths_exclude_same_core_excursions_and_censored_tails():
    path, eligible = transition_path_frames([-1, 0, -1, 0, -1, -1, 1, -1, 1, -1])
    np.testing.assert_array_equal(np.flatnonzero(path), [4, 5])
    np.testing.assert_array_equal(np.flatnonzero(eligible), np.arange(1, 9))


def test_unobserved_transition_paths_remain_censored():
    path, eligible = transition_path_frames([-1, -1, -1])
    assert not path.any()
    assert not eligible.any()


def test_slow_partition_separates_a_rare_basin_from_fast_core_exchange():
    from frustration_es.kinetics.cores import slow_core_partition

    matrix = np.array([[0.80, 0.01, 0.19], [0.01, 0.98, 0.01], [0.19, 0.01, 0.80]])
    partition, eigenvalue = slow_core_partition(matrix)
    np.testing.assert_array_equal(partition, [0, 1, 0])
    assert abs(eigenvalue - 0.97) < 1e-12
