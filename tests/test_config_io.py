import h5py
import numpy as np
import pytest
from pydantic import ValidationError

from frustration_es.config import SimulationConfig, load_config
from frustration_es.io import TrajectoryWriter, read_restart


def test_config_relative_paths_and_units():
    config = load_config("configs/ala2_smoke.yaml", require_inputs=False)
    assert config.system.topology.is_absolute()
    with pytest.raises(ValidationError):
        SimulationConfig(temperature_K=-10)
    with pytest.raises(ValidationError):
        SimulationConfig(temprature_K=300)


def test_hdf5_roundtrip(tmp_path):
    path = tmp_path / "trajectory.h5"
    with TrajectoryWriter(path, 2) as writer:
        writer.append(
            positions=np.ones((2, 3)),
            velocities=np.zeros((2, 3)),
            box_vectors=np.eye(3),
            time_ps=1,
            step=500,
            potential_energy=0,
        )
    np.testing.assert_array_equal(read_restart(path, 0)["positions"], np.ones((2, 3)))
    with h5py.File(path) as handle:
        assert handle.attrs["position_unit"] == "nm"
    with pytest.raises(FileExistsError):
        TrajectoryWriter(path, 2)
