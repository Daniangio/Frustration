"""Short constrained phase-space interventions with matched stochastic streams."""

import mdtraj as md
import numpy as np
from openmm import unit

from frustration_es.directional.local_geometry import alignment_rotation, velocity_kick
from frustration_es.features.alignment import align_frames
from frustration_es.features.representation import DistanceEncoder
from frustration_es.simulation.factory import SimulationFactory


class ProbeRunner:
    """One reusable Context; each sign restores the SAME complete RNG checkpoint.

    Unlike setState, checkpoints restore stochastic state on the same platform.
    The impulse norm is energy-matched; the actual total kinetic change contains
    the signed m*v*dv cross term, which is retained and reported for both signs.
    """

    def __init__(self, config, reference, fitting, atoms, clustering_atoms):
        if config.simulation.pressure_bar is not None:
            raise ValueError("directional probing currently requires fixed-volume NVT")
        self.config = config
        self.bundle = SimulationFactory(config).create()
        self.sim = self.bundle.simulation
        self.masses = np.array(
            [
                self.bundle.system.getParticleMass(i).value_in_unit(unit.dalton)
                for i in range(self.bundle.system.getNumParticles())
            ]
        )
        if np.any(self.masses <= 0):
            raise ValueError("directional probes require positive-mass particles")
        self.reference, self.fitting, self.atoms, self.clustering_atoms = (
            reference,
            fitting,
            atoms,
            clustering_atoms,
        )
        self.topology = md.Topology.from_openmm(self.bundle.topology)

    def _whole(self, positions, box):
        trajectory = md.Trajectory(np.asarray(positions, dtype="f4")[None], self.topology)
        if self.config.system.periodic:
            trajectory.unitcell_vectors = np.asarray(box, dtype="f4")[None]
            trajectory.make_molecules_whole(inplace=True)
        return trajectory.xyz[0].astype(float)

    def start(self, state, seed):
        integrator = self.bundle.integrator
        integrator.setRandomNumberSeed(int(seed))
        self.sim.context.reinitialize(preserveState=False)
        if self.config.system.periodic:
            self.sim.context.setPeriodicBoxVectors(*(state["box_vectors"] * unit.nanometer))
        self.sim.context.setPositions(state["positions"] * unit.nanometer)
        # Exact stored phase-space velocities, not independent redraws between signs.
        velocity = np.asarray(state["velocities"], dtype=float).copy()
        velocity -= np.average(velocity, axis=0, weights=self.masses)
        self.sim.context.setVelocities(velocity * unit.nanometer / unit.picosecond)
        self.sim.context.applyVelocityConstraints(1e-8)
        self.sim.context.setTime(0)
        self.sim.currentStep = 0
        current = self.sim.context.getState(getPositions=True, getVelocities=True)
        self.positions = current.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
        self.base_velocity = current.getVelocities(asNumpy=True).value_in_unit(
            unit.nanometer / unit.picosecond
        )
        self.box = np.asarray(state["box_vectors"])
        self.base_checkpoint = self.sim.context.createCheckpoint()
        return self.base_checkpoint

    def impulse(self, direction, energy):
        whole = self._whole(self.positions, self.box)
        rotation = alignment_rotation(whole, self.reference, self.fitting)
        raw = np.asarray(direction).reshape(-1, 3) @ rotation.T
        kick = np.zeros_like(self.positions)
        kick[self.atoms] = velocity_kick(raw, whole[self.atoms], self.masses[self.atoms], energy)
        # Constraint projection can transfer a heavy-atom impulse to its hydrogens.
        self.sim.context.loadCheckpoint(self.base_checkpoint)
        self.sim.context.setVelocities(kick * unit.nanometer / unit.picosecond)
        self.sim.context.applyVelocityConstraints(1e-8)
        kick = (
            self.sim.context.getState(getVelocities=True)
            .getVelocities(asNumpy=True)
            .value_in_unit(unit.nanometer / unit.picosecond)
        )
        kick -= np.average(kick, axis=0, weights=self.masses)
        norm = 0.5 * np.sum(self.masses[:, None] * kick**2)
        if norm < 1e-20:
            raise ValueError("constraint projection annihilated the proposed direction")
        kick *= np.sqrt(energy / norm)
        self.sim.context.loadCheckpoint(self.base_checkpoint)
        return kick

    def run(self, kick, sign, horizon_ps, interval_ps, *, stop_when=None):
        dt = self.config.simulation.timestep_fs / 1000
        total, stride = round(horizon_ps / dt), round(interval_ps / dt)
        if (
            min(total, stride) < 1
            or not np.isclose(total * dt, horizon_ps)
            or not np.isclose(stride * dt, interval_ps)
        ):
            raise ValueError("probe horizon/output interval must be complete MD steps")
        self.sim.context.loadCheckpoint(self.base_checkpoint)
        velocity = self.base_velocity + sign * kick
        self.sim.context.setVelocities(velocity * unit.nanometer / unit.picosecond)
        self.sim.context.applyVelocityConstraints(1e-8)
        actual = (
            self.sim.context.getState(getVelocities=True)
            .getVelocities(asNumpy=True)
            .value_in_unit(unit.nanometer / unit.picosecond)
        )
        effective = actual - self.base_velocity
        delta_ke = 0.5 * np.sum(self.masses[:, None] * (actual**2 - self.base_velocity**2))
        impulse_ke = 0.5 * np.sum(self.masses[:, None] * effective**2)
        features, clustering, times, energies = [], [], [], []
        completed = 0
        while True:
            state = self.sim.context.getState(getPositions=True, getEnergy=True)
            xyz = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
            potential = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
            if not np.isfinite(xyz).all() or not np.isfinite(potential):
                raise RuntimeError("nonfinite probe state")
            aligned = align_frames(self._whole(xyz, self.box)[None], self.reference, self.fitting)[
                0
            ]
            features.append(aligned[self.atoms].ravel())
            coordinates = aligned[self.clustering_atoms][None]
            clustering.append(
                DistanceEncoder().transform(coordinates)[0]
                if self.config.clustering.space == "invariants"
                else coordinates.ravel()
            )
            times.append(completed * dt)
            energies.append(potential)
            if completed == total or (stop_when is not None and stop_when(clustering[-1])):
                break
            step = min(stride, total - completed)
            self.sim.step(step)
            completed += step
        return {
            "features": np.array(features),
            "clustering_features": np.array(clustering),
            "time_ps": np.array(times),
            "potential_energy": np.array(energies),
            "effective_delta_v": effective,
            "actual_delta_ke_kj_mol": float(delta_ke),
            "impulse_ke_kj_mol": float(impulse_ke),
            "max_constraint_projection_error": float(np.max(np.abs(actual - velocity))),
        }

    def run_pair(
        self,
        direction,
        magnitude,
        horizon_ps,
        interval_ps,
        *,
        stop_when=None,
        energy_mode="symmetric_impulse",
    ):
        kick = self.impulse(direction, magnitude)
        plus_scale = minus_scale = 1.0
        if energy_mode == "matched_total_energy":
            # Solve E*a^2 +/- (m*v*dv)*a = E for positive amplitudes.
            # Stable form avoids subtracting nearly equal positive numbers.
            cross = float(np.sum(self.masses[:, None] * self.base_velocity * kick))
            root = np.hypot(cross, 2 * magnitude)

            def scale(sign):
                c = sign * cross
                return 2 * magnitude / (root + c) if c >= 0 else (root - c) / (2 * magnitude)

            plus_scale, minus_scale = scale(1), scale(-1)
        elif energy_mode != "symmetric_impulse":
            raise ValueError("unknown directional energy mode")
        return self.run(
            kick * plus_scale, 1, horizon_ps, interval_ps, stop_when=stop_when
        ), self.run(kick * minus_scale, -1, horizon_ps, interval_ps, stop_when=stop_when)
