from pathlib import Path

import h5py
import mdtraj as md
import numpy as np

from frustration_es.analysis.pipeline import extract_features
from frustration_es.config import load_config
from frustration_es.io import TrajectoryWriter
from frustration_es.learning.datasets import FrustrationDataset, fit_normalization


def test_periodic_unwrapping_and_common_alignment_reference(tmp_path):
    source = Path("data/inputs/alanine-dipeptide.pdb").resolve()
    topology = md.load(str(source))
    reference = topology.xyz[0].astype(float)
    config = load_config("configs/ala2_smoke.yaml", require_inputs=False)
    config.system.topology = source
    (tmp_path / "topology.pdb").write_text(source.read_text())
    with TrajectoryWriter(tmp_path / "trajectory.h5", len(reference)) as writer:
        for index, shift in enumerate((0, 2.8, 5.7)):
            writer.append(
                positions=(reference + shift) % 3,
                velocities=np.zeros_like(reference),
                box_vectors=np.eye(3) * 3,
                time_ps=index * 0.02,
                step=index * 10,
                potential_energy=0,
            )
    extract_features(tmp_path, config)
    with h5py.File(tmp_path / "features.h5") as handle:
        features = handle["features"][:]
        np.testing.assert_allclose(features[0], features[1], atol=5e-7)
        np.testing.assert_allclose(features[0], features[2], atol=5e-7)


def test_trajectory_splits_and_training_only_normalization():
    features = np.arange(120).reshape(30, 4).astype(float)
    dataset = FrustrationDataset(features, np.arange(30), np.repeat(np.arange(6), 5), {})
    splits = dataset.split_by_trajectory(42)
    group_sets = [set(dataset.trajectory_ids[indices]) for indices in splits.values()]
    assert all(not a & b for i, a in enumerate(group_sets) for b in group_sets[i + 1 :])
    mean, _ = fit_normalization(dataset, splits["train"])
    np.testing.assert_allclose(mean, features[splits["train"]].mean(axis=0))
