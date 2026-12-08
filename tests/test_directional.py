import numpy as np
import pytest

from frustration_es.analysis.committor_validation import (
    first_hit,
    pretransition_prefix,
    shooting_statistics,
)
from frustration_es.config import DirectionalConfig
from frustration_es.directional.candidates import GENERATORS
from frustration_es.directional.clustering import cluster_directions
from frustration_es.directional.local_dynamics import LocalDynamics
from frustration_es.directional.local_geometry import internal_projector, velocity_kick


def geometry(seed=4):
    return np.random.default_rng(seed).normal(size=(6, 3))


def test_internal_projector_and_energy_are_rotation_covariant():
    rng = np.random.default_rng(2)
    x = geometry()
    masses = np.arange(1, 7.0)
    direction = rng.normal(size=x.shape)
    kick = velocity_kick(direction, x, masses, 0.1)
    np.testing.assert_allclose((masses[:, None] * kick).sum(axis=0), 0, atol=1e-14)
    center = x - np.average(x, axis=0, weights=masses)
    np.testing.assert_allclose(np.cross(center, masses[:, None] * kick).sum(axis=0), 0, atol=1e-14)
    assert 0.5 * np.sum(masses[:, None] * kick**2) == pytest.approx(0.1)
    rotation = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    transformed = velocity_kick(direction @ rotation, x @ rotation + 10, masses, 0.1)
    np.testing.assert_allclose(transformed, kick @ rotation, atol=1e-12)
    p = internal_projector(x)
    np.testing.assert_allclose(p @ p, p, atol=1e-12)
    with pytest.raises(ValueError):
        velocity_kick(np.ones_like(x), x, masses, -0.1)


def test_generators_are_deterministic_normalized_past_only_and_internal():
    rng = np.random.default_rng(7)
    settings = DirectionalConfig(
        history_ps=[0.2], n_directions=2, random_directions=4, neighbors=20
    )
    z = geometry().ravel() + rng.normal(scale=0.03, size=(250, 18))
    model = LocalDynamics(settings, 0.1).fit([z[:100], z[100:200]])
    index = 25
    context = {
        "run": "validation",
        "position": z[index],
        "local": model.at(z[index]),
        "settings": settings,
        "dt": 0.1,
        "horizon_ps": 1,
    }
    p = internal_projector(z[index].reshape(-1, 3))
    for generator in GENERATORS.values():
        g = generator()
        first = g.generate(z[: index + 1], index, context)
        other = z.copy()
        other[index + 1 :] = 1000
        second = g.generate(other, index, context)
        assert len(first) > 0
        for a, b in zip(first, second):
            np.testing.assert_allclose(a.direction, b.direction)
            assert np.linalg.norm(a.direction) == pytest.approx(1)
            np.testing.assert_allclose(p @ a.direction, a.direction, atol=1e-10)
            assert np.isfinite(a.passive_score)
    random = GENERATORS["random"]().generate(z, index, context)
    np.testing.assert_allclose(
        np.array([d.direction for d in random]) @ np.array([d.direction for d in random]).T,
        np.eye(4),
        atol=1e-10,
    )
    assert GENERATORS["recent_persistence"]().generate(z[:1], 0, context) == []


def test_local_model_never_joins_trajectories_and_flags_support():
    rng = np.random.default_rng(3)
    first = rng.normal(size=(100, 6)) * 0.1
    second = 100 + rng.normal(size=(100, 6)) * 0.1
    model = LocalDynamics(DirectionalConfig(neighbors=20), 0.1).fit([first, second])
    assert np.max(np.linalg.norm(model.ends - model.starts, axis=1)) < 2
    assert model.at(np.full(6, 10000))["outside_support"]
    for matrix in ("covariance", "diffusion"):
        assert np.linalg.eigvalsh(model.at(first[0])[matrix]).min() > 0


def test_blind_split_and_shooting_censoring_are_explicit():
    assert pretransition_prefix([2, 2, 2, 1, 0]) == 3
    assert pretransition_prefix([2, 2]) == 2
    assert first_hit([1, 1, 2, 0], [0], [2]) == ("B", 2)
    assert first_hit([0, 1, 2], [0], [2]) == ("A", 0)
    result = shooting_statistics(["A", "B", "censored", "B"])
    assert result["q_lower"] == 0.5 and result["q_upper"] == 0.75
    assert result["q_estimate"] is None
    complete = shooting_statistics(["A", "B", "B", "B"])
    assert complete["q_estimate"] == 0.75
    assert complete["wilson_interval"][0] < 0.75 < complete["wilson_interval"][1]
    np.testing.assert_array_equal(cluster_directions([[1, 0], [-1, 0], [0, 1]]), [0, 0, 1])


@pytest.mark.integration
def test_paired_openmm_kicks_preserve_constraints_and_checkpoint_noise():
    from pathlib import Path

    import mdtraj as md

    from frustration_es.config import load_config
    from frustration_es.features.selection import select_atoms
    from frustration_es.simulation.probing import ProbeRunner

    config = load_config("configs/ala2_smoke.yaml", require_inputs=False)
    config.system.topology = Path("data/inputs/alanine-dipeptide.pdb").resolve()
    config.system.periodic = False
    config.system.forcefield = ["amber14/protein.ff14SB.xml"]
    config.simulation.platform = "Reference"
    xyz = md.load(str(config.system.topology)).xyz[0].astype(float)
    atoms = select_atoms(config.system.topology, "not element H")
    runner = ProbeRunner(config, xyz, atoms, atoms, atoms)
    state = {
        "positions": xyz,
        "velocities": np.random.default_rng(4).normal(scale=0.1, size=xyz.shape),
        "box_vectors": np.eye(3) * 3,
    }
    runner.start(state, 127)
    direction = internal_projector(xyz[atoms]) @ np.random.default_rng(3).normal(
        size=len(atoms) * 3
    )
    direction /= np.linalg.norm(direction)
    plus, minus = runner.run_pair(direction, 0.05, 0.004, 0.002)
    assert plus["impulse_ke_kj_mol"] == pytest.approx(0.05, rel=1e-6)
    assert minus["impulse_ke_kj_mol"] == pytest.approx(0.05, rel=1e-6)
    assert (plus["actual_delta_ke_kj_mol"] + minus["actual_delta_ke_kj_mol"]) / 2 == pytest.approx(
        0.05, rel=1e-6
    )
    np.testing.assert_allclose(plus["effective_delta_v"], -minus["effective_delta_v"], atol=1e-8)
    for i in range(runner.bundle.system.getNumConstraints()):
        first, second, _ = runner.bundle.system.getConstraintParameters(i)
        tangent = (xyz[first] - xyz[second]) @ (
            plus["effective_delta_v"][first] - plus["effective_delta_v"][second]
        )
        assert abs(tangent) < 1e-8
    zero = np.zeros_like(xyz)
    first = runner.run(zero, 0, 0.004, 0.002)
    second = runner.run(zero, 0, 0.004, 0.002)
    np.testing.assert_allclose(first["features"], second["features"], atol=1e-12)
    assert np.isfinite(plus["potential_energy"]).all()
    stopped_plus, stopped_minus = runner.run_pair(
        direction, 0.05, 0.02, 0.002, stop_when=lambda _: True
    )
    assert len(stopped_plus["time_ps"]) == len(stopped_minus["time_ps"]) == 1
    exact_plus, exact_minus = runner.run_pair(
        direction, 0.05, 0.004, 0.002, energy_mode="matched_total_energy"
    )
    assert exact_plus["actual_delta_ke_kj_mol"] == pytest.approx(0.05, abs=1e-8)
    assert exact_minus["actual_delta_ke_kj_mol"] == pytest.approx(0.05, abs=1e-8)


def test_blind_pipeline_never_reads_test_or_validation_future_for_candidates(tmp_path):
    import json
    from pathlib import Path

    import h5py
    import pandas as pd
    import yaml

    from frustration_es.analysis.directional_validation import run_directional
    from frustration_es.config import load_config

    config = load_config("configs/ala2_smoke.yaml", require_inputs=False)
    config.system.topology = Path("data/inputs/alanine-dipeptide.pdb").resolve()
    config.system.periodic = False
    config.directional = DirectionalConfig(
        enabled=True,
        history_ps=[0.2],
        n_directions=1,
        random_directions=2,
        neighbors=20,
        evaluation_horizon_ps=0.5,
        anchor_spacing_ps=0.5,
    )
    rng = np.random.default_rng(2)
    groups = {"discovery": [], "validation": [], "test": [str(tmp_path / "never_open_test")]}
    reference = tmp_path / "reference"
    reference.mkdir()
    runs = []
    for role in ("discovery", "validation"):
        for number in range(2):
            run = tmp_path / f"{role}_{number}"
            run.mkdir()
            runs.append(run)
            groups[role].append(str(run))
            (run / "config.yaml").write_text(yaml.safe_dump(config.model_dump(mode="json")))
            with h5py.File(run / "features.h5", "w") as h:
                h["features"] = geometry().ravel() + rng.normal(scale=0.02, size=(180, 18))
                h["time_ps"] = np.arange(180) * 0.1
                h.attrs["representation"] = "aligned_cartesian"
            states = np.r_[np.zeros(120, dtype=int), np.ones(60, dtype=int)]
            pd.DataFrame(
                {"frame_index": np.arange(180), "time_ps": np.arange(180) * 0.1, "state": states}
            ).to_parquet(reference / f"basin_frames_{len(runs) - 1:03d}.parquet")
    (tmp_path / "reference_campaign.json").write_text(json.dumps({"groups": groups}))
    (reference / "density_peak_model.json").write_text(
        json.dumps({"fit_runs": groups["discovery"], "validation_runs": groups["validation"]})
    )
    np.savez(reference / "density_peak_model.npz", not_used_by_generation=[0])
    first = run_directional(tmp_path, reference, config, tmp_path / "first", blind=True)
    for run in map(Path, groups["validation"]):
        with h5py.File(run / "features.h5", "r+") as h:
            h["features"][120:] = 10000
    second = run_directional(tmp_path, reference, config, tmp_path / "second", blind=True)
    table = pd.read_parquet(first / "directions.parquet")
    assert table.source_frame.max() < 120
    assert not {"phi", "psi", "state", "committor", "future_basin_change"} & set(table.columns)
    with (
        h5py.File(first / "direction_candidates.h5") as a,
        h5py.File(second / "direction_candidates.h5") as b,
    ):
        np.testing.assert_allclose(a["directions"][:], b["directions"][:], atol=1e-12)
    assert not (tmp_path / "never_open_test").exists()


def test_oracle_summary_retains_all_censored_directions(tmp_path):
    import json

    import pandas as pd

    from frustration_es.analysis.directional_enrichment import summarize_oracle

    data = pd.DataFrame(
        {
            "candidate_id": ["proposal", "random_control"],
            "source_run": ["validation"] * 2,
            "source_frame": [1, 1],
            "generator": ["recent_persistence", "random"],
            "passive_score": [0.2, 0.1],
            "radius_asymmetry_nm": [0.01, -0.01],
            "projection_asymmetry_nm": [0.02, 0.01],
            "delta_q": [None, None],
            "delta_q_lower": [-0.5, -0.5],
            "delta_q_upper": [0.5, 0.5],
        }
    )
    summarize_oracle(data, DirectionalConfig(), tmp_path)
    result = json.loads((tmp_path / "directional_validation.json").read_text())
    assert result["resolved_directions"] == 0
    assert result["paired_abs_delta_q_excess"] == [None]
    assert result["trajectory_excess_interval"]["interval"] is None


def test_failed_escape_requires_attempt_then_return():
    from frustration_es.directional.probes import response_metrics

    result = response_metrics(np.array([[0.0, 0], [0.2, 0], [0.0, 0]]), np.array([1.0, 0]), 0.1)
    assert result["attempted_1sigma"] and result["failed_1sigma"]
    assert not result["attempted_3sigma"] and not result["failed_3sigma"]
