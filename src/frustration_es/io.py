"""Append-only, chunked HDF5 trajectory storage. Units: nm, nm/ps, ps, kJ/mol."""

from pathlib import Path

import h5py
import numpy as np


class TrajectoryWriter:
    def __init__(self, path: Path, n_atoms: int):
        self.file = h5py.File(path, "x")
        self.file.attrs.update(
            schema_version=1,
            position_unit="nm",
            time_unit="ps",
            velocity_unit="nm/ps",
            energy_unit="kJ/mol",
        )
        for name, shape in {
            "positions": (n_atoms, 3),
            "velocities": (n_atoms, 3),
            "box_vectors": (3, 3),
            "time_ps": (),
            "step": (),
            "potential_energy": (),
        }.items():
            self.file.create_dataset(
                name,
                shape=(0, *shape),
                maxshape=(None, *shape),
                chunks=(1, *shape),
                dtype="i8" if name == "step" else "f8",
                compression="gzip",
            )

    def append(self, **values):
        if set(values) != set(self.file.keys()):
            raise ValueError("all trajectory fields are required for every frame")
        for name, value in values.items():
            dataset = self.file[name]
            dataset.resize(dataset.shape[0] + 1, axis=0)
            dataset[-1] = value
        self.file.flush()

    def close(self):
        self.file.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def read_restart(path: Path, frame: int) -> dict:
    with h5py.File(path, "r") as handle:
        return {
            name: np.asarray(handle[name][frame])
            for name in ("positions", "velocities", "box_vectors", "time_ps")
        }
