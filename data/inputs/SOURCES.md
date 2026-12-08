# Input provenance

`alanine-dipeptide.pdb` is the capped ACE–ALA–NME solute from
[Chodera lab openmmtools](https://github.com/choderalab/openmmtools/blob/main/openmmtools/data/alanine-dipeptide-gbsa/alanine-dipeptide.pdb),
downloaded on 2026-12-07. The adjacent `OPENMMTOOLS_LICENSE` preserves its MIT license.
This is an initial geometry, not an equilibrated explicit-water system or a reference
trajectory. `frustration prepare` solvates it with the configured water force field.

Preparation chooses a new solvent box using explicit padding rather than the
original PDB box. Simulation manifests hash the prepared topology. Keep the vendored
geometry and its license together when redistributing the repository.
