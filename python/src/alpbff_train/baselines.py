"""Models the fitted set is compared with: OBC2/ACE and atom counts. Units nm, kJ/mol, e."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import torch

from alpbff_train.data import ASH, Molecule
from alpbff_train.model import COULOMB, F64, born_radii, pair_distances

#: mbondi2 radii (nm); hydrogen on nitrogen is 0.13. Br and I are Bondi radii.
RADIUS = {1: 0.12, 6: 0.17, 7: 0.155, 8: 0.15, 9: 0.15, 15: 0.185, 16: 0.18, 17: 0.17, 35: 0.185, 53: 0.198}
RADIUS_H_ON_N = 0.13
#: HCT/OBC screening factors (Amber, OpenMM).
SCREENING = {1: 0.85, 6: 0.72, 7: 0.79, 8: 0.85, 9: 0.88, 15: 0.86, 16: 0.96, 17: 0.80, 35: 0.80, 53: 0.80}
DIELECTRIC = 78.5
OFFSET = 0.009
OBC = (1.0, 0.8, 4.85)
PROBE = 0.14
#: 0.0054 kcal/mol/A^2 in kJ/mol/nm^2.
SURFACE_TENSION = 2.25936


def gbsa_obc2(
    x: torch.Tensor,
    charge: torch.Tensor,
    radius: torch.Tensor,
    screening: torch.Tensor,
    surface_tension: float = SURFACE_TENSION,
) -> torch.Tensor:
    """Energy ``[C]`` of the standard GBSA-OBC model, nothing fitted: OBC-II Born radii (Onufriev,
    Bashford, Case 2004), the Still kernel and the ACE surface term, as OpenMM evaluates it."""
    _, born = born_radii(x, radius, screening, OFFSET, OBC, 1.0)
    r2 = torch.where(torch.eye(x.shape[1], dtype=torch.bool), torch.zeros((), dtype=F64), pair_distances(x) ** 2)
    bb = born[:, :, None] * born[:, None, :]
    f = torch.sqrt(r2 + bb * torch.exp(-r2 / (4.0 * bb)))
    polar = -0.5 * COULOMB * (1.0 - 1.0 / DIELECTRIC) * (torch.outer(charge, charge) / f).sum((1, 2))
    return polar + 4.0 * math.pi * surface_tension * ((radius + PROBE) ** 2 * (radius / born) ** 6).sum(-1)


def obc2(m: Molecule, x: torch.Tensor, charge_model: str = ASH) -> torch.Tensor:
    """:func:`gbsa_obc2` of a molecule with its charges of one model."""
    radius = [RADIUS_H_ON_N if t.startswith("H.N") else RADIUS[z] for z, t in zip(m.elements, m.types, strict=True)]
    screening = [SCREENING[z] for z in m.elements]
    return gbsa_obc2(x, m.charge(charge_model), torch.tensor(radius, dtype=F64), torch.tensor(screening, dtype=F64))


class AtomCounts:
    """Free energies as a linear function of the number of atoms of each element."""

    def __init__(self, train: Sequence[Molecule]) -> None:
        target = np.array([m.targets["dg_exp"] for m in train], dtype=float)
        self.coefficients = np.linalg.lstsq(np.array([self._features(m) for m in train]), target, rcond=None)[0]

    @staticmethod
    def _features(m: Molecule) -> list[float]:
        return [1.0, *(float(m.elements.count(z)) for z in RADIUS)]

    def __call__(self, m: Molecule) -> float:
        return float(np.dot(self._features(m), self.coefficients))
