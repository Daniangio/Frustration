"""Scientific checks for automatic basin discovery and independent selections."""

import numpy as np
import pytest

from frustration_es.clustering import DensityPeakModel
from frustration_es.config import ClusteringConfig
from frustration_es.features.alignment import align_frames
from frustration_es.features.representation import DistanceEncoder
from frustration_es.features.selection import select_atoms


def test_adp_finds_modes_predicts_and_persists(tmp_path):
    rng = np.random.default_rng(7)
    x = np.r_[rng.normal(-4, 0.3, (300, 6)), rng.normal(4, 0.3, (300, 6))]
    model = DensityPeakModel().fit(x)
    assert model.n_clusters == 2
    prediction = model.predict(np.array([[-4.0] * 6, [4.0] * 6]))
    assert prediction[0] != prediction[1]
    np.testing.assert_array_equal(model.predict(x), model.labels_)
    model.save(tmp_path / "model.npz")
    with np.load(tmp_path / "model.npz", allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["labels"], model.data.cluster_assignment)
    restored = DensityPeakModel.load(tmp_path / "model.npz")
    np.testing.assert_array_equal(restored.predict(np.array([[-4.0] * 6, [4.0] * 6])), prediction)
    # The explicit fitting budget is seeded and is not a requested cluster count.
    limited = DensityPeakModel(ClusteringConfig(max_fit_frames=100)).fit(x)
    repeated = DensityPeakModel(ClusteringConfig(max_fit_frames=100)).fit(x)
    np.testing.assert_array_equal(limited.fit_indices_, repeated.fit_indices_)
    assert len(limited.x) == 100
    with pytest.raises(ValueError, match="20 distinct"):
        DensityPeakModel().fit(np.zeros((100, 3)))


def test_mdanalysis_selection_and_independent_fit_atoms():
    pdb = "data/inputs/alanine-dipeptide.pdb"
    all_atoms = select_atoms(pdb, "all")
    heavy = select_atoms(pdb, "not element H")
    backbone = select_atoms(pdb, "resname ACE ALA NME and name N CA C O")
    assert len(all_atoms) == 22
    assert 3 <= len(backbone) < len(heavy) < len(all_atoms)
    with pytest.raises(ValueError, match="empty"):
        select_atoms(pdb, "resname NO_SUCH_RESIDUE")
    # A remote moving atom cannot distort alignment fitted on the first three.
    reference = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
    moving = reference.copy()
    moving[-1] += [8, 4, 1]
    rotation = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])
    frame = (moving @ rotation + 10)[None]
    aligned = align_frames(frame, reference, [0, 1, 2])
    np.testing.assert_allclose(aligned[0, :3], reference[:3], atol=1e-12)
    np.testing.assert_allclose(
        DistanceEncoder().transform(frame), DistanceEncoder().transform(moving[None])
    )


def test_local_controls_use_independent_clustering_coordinates():
    from frustration_es.frustration.local_dynamics import LocalGaussianDynamicsNull
    from frustration_es.frustration.local_null import LocalCovarianceNull
    from frustration_es.frustration.metrics import PathEfficiencyFrustration

    rng = np.random.default_rng(45)
    groups = [rng.normal(center, 0.2, (300, 5)) for center in (-4, 4)]
    trajectories = []
    for _ in groups:
        z = np.zeros((300, 2))
        for t in range(1, len(z)):
            z[t] = 0.7 * z[t - 1] + rng.normal(scale=0.1, size=2)
        trajectories.append(z)
    clustering = DensityPeakModel().fit(np.concatenate(groups))
    for control in (LocalCovarianceNull(), LocalGaussianDynamicsNull()):
        control.fit(trajectories, grouping_trajectories=groups, clustering=clustering)
        assert control.centers_.shape == (2, 2)
        assert clustering.cluster_centers_.shape == (2, 5)
        result = control.score(
            np.array([z[0] for z in trajectories]),
            [0.5, 0.5],
            PathEfficiencyFrustration(),
            5,
            64,
            grouping_features=np.array([z[0] for z in groups]),
        )
        assert np.isfinite(result["z_score"]).all()
        assert result["cluster"][0] != result["cluster"][1]


def test_interactive_selection_and_z_are_saved(tmp_path, monkeypatch):
    from pathlib import Path

    import yaml

    from frustration_es.config import load_config
    from frustration_es.interactive import configure_analysis

    config = load_config("configs/ala2_smoke.yaml", require_inputs=False)
    config.system.topology = Path("data/inputs/alanine-dipeptide.pdb").resolve()
    source, output = tmp_path / "base.yaml", tmp_path / "selected.yaml"
    source.write_text(yaml.safe_dump(config.model_dump(mode="json")))
    answers = iter(
        [
            "3",
            "resname ACE ALA NME and name N CA C O",
            "3",
            "resname ACE ALA NME and not element H",
            "bad",
            "0",
            "2.5",
        ]
    )
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    configure_analysis(source, output)
    selected = load_config(output)
    assert selected.alignment.mode == "selection"
    assert selected.clustering.space == "invariants"
    assert selected.clustering.z == 2.5
    assert selected.clustering.selection == "resname ACE ALA NME and not element H"
    with pytest.raises(FileExistsError):
        configure_analysis(source, output)
