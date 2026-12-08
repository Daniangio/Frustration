import numpy as np
from scipy.spatial.transform import Rotation

from frustration_es.features.alignment import align_frames
from frustration_es.features.representation import DistanceEncoder, encode_dihedrals
from frustration_es.frustration.metrics import PathEfficiencyFrustration


def test_framewise_rigid_transform_invariance():
    rng = np.random.default_rng(4)
    xyz = rng.normal(size=(30, 8, 3))
    rotations = Rotation.random(30, random_state=rng).as_matrix()
    moved = xyz @ rotations + rng.normal(size=(30, 1, 3))
    original = align_frames(xyz, xyz[0])
    recovered = align_frames(moved, xyz[0])
    np.testing.assert_allclose(original, recovered, atol=1e-12)
    np.testing.assert_allclose(DistanceEncoder().transform(xyz), DistanceEncoder().transform(moved))
    metric = PathEfficiencyFrustration()
    np.testing.assert_allclose(
        metric.compute(original.reshape(30, -1), np.arange(30), 5),
        metric.compute(recovered.reshape(30, -1), np.arange(30), 5),
    )


def test_angle_periodicity():
    np.testing.assert_allclose(
        encode_dihedrals(np.array([[np.pi], [-np.pi]]))[0],
        encode_dihedrals(np.array([[np.pi], [-np.pi]]))[1],
        atol=1e-15,
    )
