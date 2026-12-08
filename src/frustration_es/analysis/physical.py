"""Physical sanity checks from stored velocities, energies, boxes and serialized masses."""

from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from openmm import XmlSerializer, unit

from frustration_es.provenance import write_json


def velocity_temperature(velocities, masses, degrees_of_freedom):
    """2 KE/(R dof), with Da and nm/ps giving KE in kJ/mol.

    This is a velocity-based estimate; integrator staggering can affect its precise
    interpretation. It is a sanity diagnostic, not a thermostat-distribution test.
    """
    if degrees_of_freedom <= 0:
        raise ValueError("positive thermal degrees of freedom required")
    kinetic = 0.5 * np.einsum("tni,n,tni->t", velocities, masses, velocities)
    return 2 * kinetic / (0.008314462618 * degrees_of_freedom)


def physical_diagnostics(run: Path):
    system = XmlSerializer.deserialize((run / "system.xml").read_text())
    masses = np.array(
        [
            system.getParticleMass(i).value_in_unit(unit.dalton)
            for i in range(system.getNumParticles())
        ]
    )
    dof = 3 * np.count_nonzero(masses) - system.getNumConstraints()
    if any(force.__class__.__name__ == "CMMotionRemover" for force in system.getForces()):
        dof -= 3
    temperature, energies, volumes, times = [], [], [], []
    with h5py.File(run / "trajectory.h5", "r") as handle:
        for start in range(0, len(handle["time_ps"]), 1024):
            stop = start + 1024
            temperature.extend(velocity_temperature(handle["velocities"][start:stop], masses, dof))
            energies.extend(handle["potential_energy"][start:stop])
            volumes.extend(np.linalg.det(handle["box_vectors"][start:stop]))
            times.extend(handle["time_ps"][start:stop])
    temperature, energies, volumes = map(np.asarray, (temperature, energies, volumes))
    if not (
        np.isfinite(temperature).all()
        and np.isfinite(energies).all()
        and np.isfinite(volumes).all()
        and np.all(volumes > 0)
    ):
        raise ValueError(f"nonfinite thermodynamic state or nonpositive box volume in {run}")
    blocks = np.array_split(energies, min(5, len(energies)))
    result = {
        "frames": len(energies),
        "thermal_dof": int(dof),
        "duration_ps": float(times[-1] - times[0]),
        "velocity_temperature_mean_K": float(temperature.mean()),
        "velocity_temperature_std_K": float(temperature.std()),
        "potential_energy_mean_kJ_mol": float(energies.mean()),
        "potential_energy_block_means_kJ_mol": [float(block.mean()) for block in blocks],
        "mass_density_mean_g_ml": float(np.mean(masses.sum() * 0.00166053906660 / volumes)),
        "volume_mean_nm3": float(volumes.mean()),
        "temperature_note": "Velocity-based sanity estimate, not a thermostat-distribution validation.",
    }
    write_json(run / "physical_metrics.json", result)
    pd.DataFrame(
        {
            "time_ps": times,
            "velocity_temperature_K": temperature,
            "potential_energy_kJ_mol": energies,
            "volume_nm3": volumes,
            "mass_density_g_ml": masses.sum() * 0.00166053906660 / volumes,
        }
    ).to_parquet(run / "physical_timeseries.parquet", index=False)
    return result
