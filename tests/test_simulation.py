from pathlib import Path

import h5py
import numpy as np
import pytest

from frustration_es.config import load_config
from frustration_es.simulation.runner import run_simulation


@pytest.mark.integration
def test_short_openmm_and_checkpoint(tmp_path):
    config = load_config("configs/ala2_smoke.yaml", require_inputs=False)
    config.system.topology = Path("data/inputs/alanine-dipeptide.pdb").resolve()
    config.system.periodic = False
    config.system.forcefield = ["amber14/protein.ff14SB.xml"]
    config.simulation.platform = "Reference"
    config.simulation.production_steps = 200
    config.simulation.equilibration_steps = 10
    config.frustration.horizons_ps = [0.04, 0.1]
    config.frustration.null_samples = 32
    config.output.directory = tmp_path / "first"
    first = run_simulation(config)
    with h5py.File(first / "trajectory.h5") as handle:
        final = handle["positions"][-1]
        assert np.isfinite(final).all()
        assert len(handle["time_ps"]) == 21
    config.output.directory = tmp_path / "restarted"
    config.simulation.production_steps = 200
    second = run_simulation(config, checkpoint=first / "checkpoint.chk")
    with h5py.File(second / "trajectory.h5") as handle:
        np.testing.assert_allclose(handle["positions"][0], final, atol=1e-12)

    # Run the full analysis and a parallel adaptive round as an engineering test.
    import json

    from frustration_es.analysis.pipeline import compute_labels
    from frustration_es.enhanced_sampling.controller import run_campaign
    from frustration_es.kinetics.reference import build_reference
    from frustration_es.plotting.diagnostics import plot_diagnostics

    compute_labels(first, config)
    build_reference(first, config)
    plot_diagnostics(first)
    # Reanalysis creates new analysis files and links MD inputs; old labels survive.
    from frustration_es.analysis.reanalyze import reanalyze_campaign

    old_labels = (first / "labels.parquet").read_bytes()
    test_run = tmp_path / "unopened_test"
    (tmp_path / "reference_campaign.json").write_text(
        json.dumps(
            {
                "groups": {
                    "discovery": [str(first)],
                    "validation": [str(second)],
                    "test": [str(test_run)],
                }
            }
        )
    )
    reanalysis = reanalyze_campaign(tmp_path, tmp_path / "reanalysis", config)
    analyzed = next(reanalysis.glob("discovery_*"))
    assert (analyzed / "trajectory.h5").is_symlink()
    assert (analyzed / "labels.parquet").is_file()
    assert (first / "labels.parquet").read_bytes() == old_labels
    assert not test_run.exists()
    config.output.directory = tmp_path / "campaign"
    config.adaptive.n_select = 1
    config.adaptive.rounds = 1
    config.adaptive.children_per_parent = 2
    config.adaptive.workers = 2
    descendants = run_campaign(config, [first])
    assert len(descendants) == 2
    seeds = []
    for run in map(Path, descendants):
        manifest = json.loads((run / "run_manifest.json").read_text())
        assert manifest["status"] == "complete"
        assert manifest["parent"]["trajectory"] == str(first / "trajectory.h5")
        assert (run / "labels.parquet").is_file()
        seeds.append(manifest["seed"])
    assert len(set(seeds)) == 2
