"""Validated interactive configuration writer, shared by the terminal runner."""

import math

import yaml

from frustration_es.config import load_config
from frustration_es.features.selection import mode_selection, select_atoms

EXAMPLES = (
    "all",
    "not element H",
    "protein and backbone",
    "resname ACE ALA NME and not element H",
    "resid 1:10 and name N CA C O",
    "not resname HOH WAT SOL and not element H",
)


def _choice(prompt, choices, default):
    while True:
        answer = input(f"{prompt} [{default}]: ").strip() or default
        if answer in choices:
            return choices[answer]
        print("Choose one of: " + ", ".join(choices))


def configure_analysis(source, output):
    config = load_config(source)
    if output.exists():
        raise FileExistsError(output)
    print("MDAnalysis selection examples (atom indices are 0-based; resid uses PDB numbering):")
    for selection in EXAMPLES:
        print(f"  {selection}")
    print("All/heavy include solvent. Use a custom selection to restrict to solute.")
    config.alignment.mode = _choice(
        "Align: 1 all atoms; 2 heavy atoms; 3 custom selection",
        {"1": "all", "2": "heavy", "3": "selection"},
        "2",
    )
    if config.alignment.mode == "selection":
        config.alignment.selection = input("Alignment MDAnalysis selection: ").strip()
    config.clustering.space = _choice(
        "Cluster: 1 all atoms; 2 heavy atoms; 3 distance invariants; 4 custom selection",
        {"1": "all", "2": "heavy", "3": "invariants", "4": "selection"},
        "2",
    )
    if config.clustering.space in {"selection", "invariants"}:
        config.clustering.selection = (
            input("Clustering MDAnalysis selection [not element H]: ").strip() or "not element H"
        )
    while True:
        try:
            z = float(input("ADP merging Z [3]: ").strip() or "3")
            if math.isfinite(z) and z > 0:
                config.clustering.z = z
                break
        except ValueError:
            pass
        print("Z must be a finite positive number.")
    for name, mode, selection in (
        ("alignment", config.alignment.mode, config.alignment.selection),
        ("clustering", config.clustering.space, config.clustering.selection),
    ):
        indices = select_atoms(config.system.topology, mode_selection(mode, selection))
        if name == "alignment" and len(indices) < 3:
            raise ValueError("alignment requires at least three atoms")
        if name == "clustering" and mode == "invariants" and len(indices) < 2:
            raise ValueError("distance invariants require at least two atoms")
        print(f"{name}: {len(indices)} atoms")
    config = type(config).model_validate(config.model_dump())
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as handle:
        yaml.safe_dump(config.model_dump(mode="json"), handle)
    print(f"Saved {output}; use this config when running an experiment or reanalysis.")
