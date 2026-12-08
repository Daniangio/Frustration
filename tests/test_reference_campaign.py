import json

import pytest

from frustration_es.config import load_config
from frustration_es.simulation.reference_campaign import run_reference_campaign


def test_campaign_keeps_test_replica_raw(tmp_path, monkeypatch):
    import frustration_es.plotting.diagnostics as plotting
    import frustration_es.simulation.reference_campaign as service
    from frustration_es.analysis import pipeline
    from frustration_es.kinetics import reference

    config = load_config("configs/ala2_smoke.yaml", require_inputs=False)
    config.output.directory = tmp_path / "replicas"
    analyzed = []

    def fake_run(replica):
        replica.output.directory.mkdir()
        return replica.output.directory

    monkeypatch.setattr(service, "run_simulation", fake_run)
    monkeypatch.setattr(pipeline, "compute_labels", lambda run, cfg: analyzed.append(run.name))
    monkeypatch.setattr(reference, "build_reference", lambda *args: None)
    monkeypatch.setattr(plotting, "plot_diagnostics", lambda *args: None)
    root = run_reference_campaign(config, [11], [22], [33])
    assert analyzed == ["discovery_seed_11", "validation_seed_22"]
    manifest = json.loads((root / "reference_campaign.json").read_text())
    assert manifest["status"] == "complete"
    assert len(manifest["completed"]) == 3


def test_campaign_rejects_reused_seeds_before_writing(tmp_path):
    config = load_config("configs/ala2_smoke.yaml", require_inputs=False)
    config.output.directory = tmp_path / "invalid"
    with pytest.raises(ValueError):
        run_reference_campaign(config, [11], [11], [33])
    assert not config.output.directory.exists()


def test_augmentation_preserves_original_test_group(tmp_path, monkeypatch):
    import frustration_es.plotting.diagnostics as plotting
    import frustration_es.simulation.reference_campaign as service
    from frustration_es.analysis import pipeline
    from frustration_es.kinetics import reference

    config = load_config("configs/ala2_smoke.yaml", require_inputs=False)
    config.output.directory = tmp_path / "replicas"
    # Use an existing topology so the augmentation config can validate its inputs.
    from pathlib import Path

    config.system.topology = Path("data/inputs/alanine-dipeptide.pdb").resolve()
    launched = []

    def fake_run(replica):
        replica.output.directory.mkdir()
        launched.append(replica.simulation.seed)
        return replica.output.directory

    monkeypatch.setattr(service, "run_simulation", fake_run)
    monkeypatch.setattr(pipeline, "compute_labels", lambda *args: None)
    monkeypatch.setattr(reference, "build_reference", lambda *args: None)
    monkeypatch.setattr(plotting, "plot_diagnostics", lambda *args: None)
    root = run_reference_campaign(config, [11], [22], [33])
    service.augment_reference_campaign(root, [44], [55])
    manifest = json.loads((root / "reference_campaign.json").read_text())
    assert manifest["seed_groups"]["test"] == [33]
    assert launched == [11, 22, 33, 44, 55]
    assert len(manifest["completed"]) == 5
    assert not (root / ".augmentation.lock").exists()
    with pytest.raises(ValueError):
        service.augment_reference_campaign(root, [33])
