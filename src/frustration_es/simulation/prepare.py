"""Prepare explicit-water Ala2 from a vendored, attributed capped peptide."""

import logging
import random
from pathlib import Path

from openmm import app, unit

from frustration_es.config import ExperimentConfig

logger = logging.getLogger(__name__)


def prepare_alanine(config: ExperimentConfig, solute: Path, padding_nm: float = 1.2):
    target = config.system.topology
    if target.exists():
        raise FileExistsError(f"refusing to replace prepared topology {target}")
    # OpenMM's water placement is deterministic; seed any Python-level placement choices.
    random.seed(config.simulation.seed)
    pdb = app.PDBFile(str(solute))
    modeller = app.Modeller(pdb.topology, pdb.positions)
    ff = app.ForceField(*config.system.forcefield)
    modeller.addSolvent(ff, model="tip3p", padding=padding_nm * unit.nanometer)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w") as handle:
        app.PDBFile.writeFile(modeller.topology, modeller.positions, handle)
    logger.info("Prepared %s (%d atoms)", target, modeller.topology.getNumAtoms())
