"""The energy model of docs/MODEL.md in PyTorch (f64; nm, kJ/mol, e).

Coordinates are ``x`` ``[C, N, 3]``: ``C`` conformers of one molecule. Every function
is differentiable to second order in coordinates and parameters, which force matching
needs. Gradients come from autograd.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Mapping
from typing import Any

import numpy as np
import torch

from alpbff_train import REPO_ROOT

F64 = torch.float64
#: The Coulomb constant 1/(4 pi eps_0), kJ/mol nm e^-2.
COULOMB = 138.93545764438198

#: The terms of the energy, in the order they are reported.
TERMS = ("generalized_born", "alpb_shape", "surface_tension", "charge_surface", "shift")
#: Per-atom parameters.
ATOM_FIELDS = ("born_radius", "descreening", "sasa_radius", "surface_tension", "charge_surface")

Number = float | torch.Tensor


def _pairs(n: int) -> tuple[torch.Tensor, torch.Tensor]:
    i, j = torch.triu_indices(n, n, offset=1)
    return i, j


def pair_distances(x: torch.Tensor) -> torch.Tensor:
    """``|x_j - x_i|`` ``[C, N, N]`` with 1 on the diagonal, so that ``sqrt`` stays differentiable."""
    d = x[:, None, :, :] - x[:, :, None, :]
    eye = torch.eye(x.shape[1], dtype=torch.bool)
    return torch.sqrt(torch.where(eye, torch.ones((), dtype=F64), (d * d).sum(-1)))


# --- Born radii -------------------------------------------------------------


def descreening_integral(r: torch.Tensor, rho: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """HCT pair integral of a sphere of radius ``s`` at distance ``r`` from an atom of radius ``rho``."""
    u = r + s
    lower = torch.maximum(rho, (r - s).abs())
    a, b = 1.0 / lower, 1.0 / u
    g = a - b + (r / 4.0) * (b * b - a * a) + torch.log(lower / u) / (2.0 * r) + s * s / (4.0 * r) * (a * a - b * b)
    g = g + torch.where(rho < s - r, 2.0 * (1.0 / rho - a), torch.zeros_like(g))
    return torch.where(rho >= u, torch.zeros_like(g), g)


def born_radii(
    x: torch.Tensor,
    radius: torch.Tensor,
    descreening: torch.Tensor,
    offset: float,
    obc: tuple[float, float, float],
    scale: Number,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(psi, B)``: the descreening sums and OBC-II Born radii (nm), each ``[C, N]``."""
    rho = radius - offset
    g = descreening_integral(pair_distances(x), rho[:, None], (descreening * rho)[None, :])
    g = torch.where(torch.eye(x.shape[1], dtype=torch.bool), torch.zeros_like(g), g)
    psi = rho / 2.0 * g.sum(-1)
    a, b, c = obc
    return psi, scale / (1.0 / rho - torch.tanh(a * psi - b * psi * psi + c * psi * psi * psi) / radius)


# --- Electrostatics ---------------------------------------------------------


def generalized_born(x: torch.Tensor, born: torch.Tensor, charge: torch.Tensor, zeta: float) -> torch.Tensor:
    """``sum_i q_i^2 / 2B_i + sum_{i<j} q_i q_j / f_ij`` with the P16 kernel, without its prefactor."""
    i, j = _pairs(x.shape[1])
    d = x[:, j] - x[:, i]
    r = torch.sqrt((d * d).sum(-1))
    a = torch.sqrt(born[:, i] * born[:, j])
    f = r + a * (1.0 + zeta * r / (16.0 * a)) ** -16.0
    return (charge * charge / (2.0 * born)).sum(-1) + (charge[i] * charge[j] / f).sum(-1)


def electrostatic_size(x: torch.Tensor, radius: torch.Tensor) -> torch.Tensor:
    """``A_det`` (nm) from the inertia tensor of the spheres, ``[C]``."""
    w = radius**3
    v = x - ((w[:, None] * x).sum(1) / w.sum())[:, None, :]
    diagonal = (w * ((v * v).sum(-1) + 0.4 * radius * radius)).sum(-1)
    m = diagonal[:, None, None] * torch.eye(3, dtype=F64) - torch.einsum("n,cni,cnj->cij", w, v, v)
    det = (
        m[:, 0, 0] * (m[:, 1, 1] * m[:, 2, 2] - m[:, 1, 2] * m[:, 2, 1])
        - m[:, 0, 1] * (m[:, 1, 0] * m[:, 2, 2] - m[:, 1, 2] * m[:, 2, 0])
        + m[:, 0, 2] * (m[:, 1, 0] * m[:, 2, 1] - m[:, 1, 1] * m[:, 2, 0])
    )
    return torch.sqrt(det ** (1.0 / 3.0) / (0.4 * w.sum()))


# --- Surface ----------------------------------------------------------------


@functools.cache
def lebedev() -> tuple[torch.Tensor, torch.Tensor]:
    """Unit vectors ``[194, 3]`` and weights (sum 1) of ``spec/lebedev/194.txt``."""
    data = np.loadtxt(REPO_ROOT / "spec" / "lebedev" / "194.txt", dtype=np.float64)
    return torch.tensor(data[:, :3]), torch.tensor(data[:, 3])


def switch(u: torch.Tensor, w: float) -> torch.Tensor:
    """Cubic switch from 0 (``u <= -w``) to 1 (``u >= w``)."""
    t = u.clamp(-w, w) / w
    return 0.5 + 0.75 * t - 0.25 * t**3


def surface_areas(x: torch.Tensor, sphere: torch.Tensor, w: float) -> torch.Tensor:
    """Smooth solvent-accessible areas (nm^2) of spheres of radius ``sphere``, ``[C, N]``.

    A grid point's exposure is the product of the switches of all other atoms. The
    factors are first classified without autograd; only those strictly between 0 and 1
    of points that no atom buries are then evaluated with it.
    """
    points, weights = lebedev()
    c, n, _ = x.shape
    size = points.shape[0]
    norm2 = (points * points).sum(-1)
    d = x[:, :, None, :] - x[:, None, :, :]  # x_i - x_j

    with torch.no_grad():
        near = (d * d).sum(-1) < (sphere[:, None] + sphere[None, :] + w) ** 2
        near[:, torch.arange(n), torch.arange(n)] = False
        ci, i, j = near.nonzero(as_tuple=True)
        dij = d[ci, i, j]
        u = 2.0 * sphere[i, None] * (dij @ points.T)
        u += (dij * dij).sum(-1, keepdim=True) + (sphere[i] ** 2)[:, None] * norm2
        u = u.clamp_min_(1e-300).sqrt_() - sphere[j, None]
        row = ci * n + i
        buried = torch.zeros(c * n, size).index_add_(0, row, (u <= -w).float()) > 0.0
        pair, k = ((u < w) & (u > -w) & ~buried[row]).nonzero(as_tuple=True)
        ci, i, j, row = ci[pair], i[pair], j[pair], row[pair]
    dij = d[ci, i, j]
    r2 = (dij * dij).sum(-1) + 2.0 * sphere[i] * (dij * points[k]).sum(-1) + sphere[i] ** 2 * norm2[k]
    log_s = torch.log(switch(torch.sqrt(r2.clamp_min(1e-300)) - sphere[j], w).clamp_min(1e-300))
    log_p = torch.zeros(c * n * size, dtype=F64).index_add(0, row * size + k, log_s).view(c * n, size)
    exposure = torch.where(buried, torch.zeros((), dtype=F64), torch.exp(log_p))
    return 4.0 * math.pi * (sphere * sphere + w * w / 5.0) * (exposure * weights).sum(-1).view(c, n)


# --- Assembly ---------------------------------------------------------------


def evaluate(
    x: torch.Tensor, charge: torch.Tensor, atoms: Mapping[str, torch.Tensor], g: Mapping[str, Any]
) -> dict[str, torch.Tensor]:
    """Energies ``[C]`` of every term and ``"total"``; ``"psi"``, ``"born_radii"`` and ``"sasa"`` ``[C, N]``.

    ``atoms`` holds :data:`ATOM_FIELDS`, ``g`` the global parameters of :mod:`alpbff_train.params`.
    """
    eps, alpha = g["solvent_dielectric"], g["alpb_alpha"]
    k = COULOMB * (1.0 / eps - 1.0) / (1.0 + alpha / eps)
    psi, born = born_radii(
        x, atoms["born_radius"], atoms["descreening"], g["born_offset"], g["obc"], g["born_scale"]
    )
    sphere = atoms["sasa_radius"] + g["probe_radius"]
    area = surface_areas(x, sphere, g["sasa_smoothing"])
    total_charge = charge.sum()
    out = {
        "generalized_born": k * generalized_born(x, born, charge, g["p16_zeta"]),
        "alpb_shape": 0.5 * k * alpha / eps * total_charge**2 / electrostatic_size(x, atoms["born_radius"]),
        "surface_tension": (atoms["surface_tension"] * area).sum(-1),
        "charge_surface": (atoms["charge_surface"] * charge**2 * area / (4.0 * math.pi * sphere * sphere)).sum(-1),
        "shift": g["energy_shift"] * torch.ones(x.shape[0], dtype=F64),
    }
    out["total"] = sum(out[t] for t in TERMS)  # type: ignore[assignment]
    return {**out, "psi": psi, "born_radii": born, "sasa": area}


def gradient(energy: torch.Tensor, x: torch.Tensor, *, create_graph: bool = False) -> torch.Tensor:
    """``d energy / d x``; zero for an energy that does not depend on ``x``."""
    if not energy.requires_grad:
        return torch.zeros_like(x)
    (g,) = torch.autograd.grad(energy.sum(), x, create_graph=create_graph, retain_graph=True, allow_unused=True)
    return torch.zeros_like(x) if g is None else g
