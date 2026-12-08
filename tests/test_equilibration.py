import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from openmm import app, unit

from frustration_es.config import load_config
from frustration_es.io import TrajectoryWriter
from frustration_es.simulation.equilibrate import equilibrate_system, export_equilibrated_system


def test_export_uses_a_sample_near_late_mean_volume(tmp_path):
    source = Path("data/inputs/alanine-dipeptide.pdb").resolve()
    pdb = app.PDBFile(str(source))
    config = load_config("configs/ala2_smoke.yaml", require_inputs=False)
    config.system.topology = source
    config.simulation.pressure_bar = 1.0
    run = tmp_path / "npt"
    run.mkdir()
    (run / "config.yaml").write_text(yaml.safe_dump(config.model_dump(mode="json")))
    (run / "topology.pdb").write_text(source.read_text())
    (run / "run_manifest.json").write_text(json.dumps({"status": "complete"}))
    xyz = np.asarray(pdb.positions.value_in_unit(unit.nanometer))
    with TrajectoryWriter(run / "trajectory.h5", len(xyz)) as writer:
        for i, volume in enumerate((27, 8, 8, 8.1, 8.9, 8)):
            writer.append(
                positions=xyz,
                velocities=np.zeros_like(xyz),
                box_vectors=np.eye(3) * np.cbrt(volume),
                time_ps=i,
                step=i * 500,
                potential_energy=0,
            )
    destination = tmp_path / "prepared.pdb"
    export_equilibrated_system(run, destination)
    provenance = json.loads(destination.with_suffix(".provenance.json").read_text())
    assert provenance["source_frame"] == 3
    prepared = app.PDBFile(str(destination))
    box = prepared.topology.getPeriodicBoxVectors().value_in_unit(unit.nanometer)
    assert abs(np.linalg.det(box) - 8.1) < 0.002
    np.testing.assert_allclose(
        np.asarray(prepared.positions.value_in_unit(unit.nanometer)), xyz, atol=1e-4
    )
    with pytest.raises(FileExistsError):
        export_equilibrated_system(run, destination)


def test_equilibration_rejects_nvt_before_launch(tmp_path):
    config = load_config("configs/ala2_smoke.yaml", require_inputs=False)
    with pytest.raises(ValueError):
        equilibrate_system(config, tmp_path / "should_not_exist.pdb")
    assert not (tmp_path / "should_not_exist.pdb").exists()
