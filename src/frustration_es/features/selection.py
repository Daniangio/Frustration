"""One MDAnalysis selection dialect for fitting and representation atom sets."""

import MDAnalysis as mda
import numpy as np


def select_atoms(topology, selection):
    universe = mda.Universe(str(topology))
    try:
        indices = universe.select_atoms(selection).indices
    except Exception as exc:
        raise ValueError(f"Invalid MDAnalysis selection {selection!r}: {exc}") from exc
    if not len(indices):
        raise ValueError(f"MDAnalysis selection is empty: {selection!r}")
    return np.asarray(indices, dtype=int)


def mode_selection(mode, custom):
    return {"all": "all", "heavy": "not element H", "invariants": custom}.get(mode, custom)
