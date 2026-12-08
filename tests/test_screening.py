import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
import yaml
from openmm import System, XmlSerializer

from frustration_es.analysis.physical import velocity_temperature
from frustration_es.analysis.screening import (
    ScreeningConfig,
    assess_reference_campaign,
    density_conditioned_shuffle,
    escape_reference,
)
from frustration_es.config import load_config
from frustration_es.frustration.metrics import PathEfficiencyFrustration
from frustration_es.frustration.null_models import CovarianceGaussianNull
from frustration_es.io import TrajectoryWriter


def test_covariance_null_matches_anisotropy_and_correlation():
    rng = np.random.default_rng(9)
    trajectories = []
    root = np.array([[2.0, 0], [0.4, 0.2]])
    for _ in range(3):
        delta = rng.normal(size=(10000, 2)) @ root.T
        for i in range(1, len(delta)):
            delta[i] = 0.6 * delta[i - 1] + 0.8 * delta[i]
        trajectories.append(np.cumsum(delta, axis=0))
    model = CovarianceGaussianNull(seed=19).fit(trajectories)
    assert abs(model.correlation - 0.6) < 0.03
    sampled = model.sample(1000, 30, 2)
    observed = np.cov(np.diff(sampled, axis=1).reshape(-1, 2), rowvar=False)
    np.testing.assert_allclose(observed, root @ root.T, rtol=0.08, atol=0.02)
    with pytest.raises(ValueError):
        CovarianceGaussianNull().sample(10, 10, 2)


def test_escape_reference_does_not_join_runs_or_invent_exits():
    counts, probability = escape_reference(
        [np.array([0, 0, 0]), np.array([1, 1, 1])], 2, 1, min_anchors=1, min_exits=1
    )
    np.testing.assert_array_equal(counts, np.diag([2, 2]))
    assert np.isnan(probability).all()
    _, probability = escape_reference([np.array([0, 0, 1, 0, 1, 1])], 2, 1, 1, 1)
    np.testing.assert_allclose(probability, [2 / 3, 1 / 2])


def test_density_shuffle_retains_a_density_confounder():
    density = np.arange(200, dtype=float)
    result = density_conditioned_shuffle(density, density, density, bins=10, repeats=20, seed=11)
    assert result["shuffle_mean_rho"] > 0.98
    assert "p_value" not in result


def test_velocity_temperature_has_correct_units():
    masses = np.array([12.0, 16.0])
    rng = np.random.default_rng(7)
    velocities = (
        rng.normal(size=(50000, 2, 3)) * np.sqrt(0.008314462618 * 300 / masses)[None, :, None]
    )
    assert abs(velocity_temperature(velocities, masses, 6).mean() - 300) < 3


def test_assessment_does_not_open_held_out_data(tmp_path):
    config = load_config("configs/ala2_smoke.yaml", require_inputs=False)
    config.system.topology = Path("data/inputs/alanine-dipeptide.pdb").resolve()
    config.system.periodic = False
    config.frustration.horizons_ps = [0.04, 0.1]
    config.frustration.metrics = ["path"]
    config.frustration.null_samples = 32
    times = np.arange(41) * 0.02
    system = System()
    for _ in range(3):
        system.addParticle(12)
    groups = {"discovery": [], "validation": [], "test": [str(tmp_path / "never_created_test")]}
    for role in ("discovery", "validation"):
        run = tmp_path / role
        run.mkdir()
        groups[role] = [str(run)]
        (run / "config.yaml").write_text(yaml.safe_dump(config.model_dump(mode="json")))
        (run / "system.xml").write_text(XmlSerializer.serialize(system))
        (run / "system_metadata.json").write_text(json.dumps({"topology_sha256": "same"}))
        with TrajectoryWriter(run / "trajectory.h5", 3) as writer:
            for i, time in enumerate(times):
                writer.append(
                    positions=np.zeros((3, 3)),
                    velocities=np.ones((3, 3)),
                    box_vectors=np.eye(3) * 3,
                    time_ps=time,
                    step=i * 10,
                    potential_energy=-100,
                )
        features = (
            np.random.default_rng(4 if role == "discovery" else 8)
            .normal(size=(41, 3))
            .cumsum(axis=0)
        )
        with h5py.File(run / "features.h5", "w") as handle:
            handle.create_dataset("features", data=features)
            handle.create_dataset("clustering_features", data=features)
            handle.create_dataset("time_ps", data=times)
            handle.attrs["alignment_config"] = json.dumps(config.alignment.model_dump())
            handle.attrs["clustering_config"] = json.dumps(config.clustering.model_dump())
            handle.attrs["selection"] = config.features.selection
            handle.attrs["representation"] = config.features.representation
        reference = pd.DataFrame(
            {
                "frame_index": np.arange(41),
                "state": np.arange(41) % 2,
                "time_ps": times,
                "phi": np.zeros(41),
                "psi": np.zeros(41),
            }
        )
        reference.to_parquet(run / "reference_frames.parquet")
        tables = []
        for horizon in config.frustration.horizons_ps:
            raw = PathEfficiencyFrustration().compute(features, times, horizon)
            tables.append(
                pd.DataFrame(
                    {
                        "frame_index": np.arange(len(raw)),
                        "metric": "path",
                        "horizon_ps": horizon,
                        "raw_score": raw,
                        "z_score": raw,
                        "path_length": np.ones(len(raw)),
                        "local_density": np.arange(len(raw)),
                    }
                )
            )
        pd.concat(tables).to_parquet(run / "labels.parquet")
    (tmp_path / "reference_campaign.json").write_text(json.dumps({"groups": groups}))
    output = tmp_path / "assessment"
    result = assess_reference_campaign(
        tmp_path,
        output,
        ScreeningConfig(
            primary_horizon_ps=0.04,
            primary_reference_lag_ps=0.1,
            reference_lags_ps=(0.04, 0.1),
            min_reference_anchors=1,
            min_reference_exits=1,
            conditional_shuffles=10,
        ),
    )
    assert result["excluded_test_runs"] == groups["test"]
    assert not (tmp_path / "never_created_test").exists()
    assert (output / "validation_screening.csv").is_file()
    from frustration_es.analysis.kinetic_validation import (
        KineticValidationConfig,
        validate_kinetics,
    )

    advanced = tmp_path / "advanced_assessment"
    validate_kinetics(
        tmp_path,
        advanced,
        KineticValidationConfig(
            lags_ps=(0.04, 0.1),
            local_null_samples=32,
            screened_horizons_ps=(0.04, 0.1),
            evaluation_spacing_ps=0.1,
        ),
    )
    assert (advanced / "local_null_validation.csv").is_file()
    assert (advanced / "trajectory_bootstrap.json").is_file()
    assert not (tmp_path / "never_created_test").exists()
