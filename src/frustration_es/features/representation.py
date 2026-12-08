"""Encoder strategy interface keeps downstream metrics independent of representation."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from frustration_es.features.alignment import align_frames


class Encoder(Protocol):
    def transform(self, coordinates: np.ndarray) -> np.ndarray: ...


@dataclass
class AlignedCartesianEncoder:
    reference: np.ndarray

    def transform(self, coordinates):
        aligned = align_frames(coordinates, self.reference)
        return aligned.reshape(len(aligned), -1)


class DistanceEncoder:
    def transform(self, coordinates):
        i, j = np.triu_indices(coordinates.shape[1], k=1)
        return np.linalg.norm(coordinates[:, i] - coordinates[:, j], axis=-1)


def encode_dihedrals(angles):
    return np.stack((np.sin(angles), np.cos(angles)), axis=-1).reshape(len(angles), -1)
