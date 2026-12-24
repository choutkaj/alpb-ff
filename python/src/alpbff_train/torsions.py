"""Projection of atomic forces on the rotation about bonds (docs/PROTOCOL.md).

For a bond ``a-b`` with unit axis ``e``, the torque of the forces on side ``s`` is
``Q_s = sum_{i in s} e . ((r_i - r_a) x F_i)``. The exact forces of a rotation-invariant
energy give ``Q_b = -Q_a``, minus the derivative of the energy with respect to the torsion.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

#: An atom with two neighbours at a wider angle (degrees) is linear.
LINEAR_DEGREES = 160.0


def _side(nbr: list[list[int]], start: int, blocked: int) -> list[int] | None:
    """Atoms on the side of ``start`` of its bond to ``blocked``; ``None`` for a ring bond."""
    seen, stack = {start}, [start]
    while stack:
        i = stack.pop()
        for j in nbr[i]:
            if j == blocked:
                if i != start:
                    return None
            elif j not in seen:
                seen.add(j)
                stack.append(j)
    return sorted(seen)


def rotatable_bonds(
    elements: Sequence[int], bonds: Sequence[Sequence[int | bool]], x: np.ndarray
) -> list[tuple[int, int, np.ndarray]]:
    """``(a, b, mask of b's side)`` for each acyclic bond between two heavy atoms that each have
    another heavy neighbour and are not linear in the geometry ``x`` (nm)."""
    element = np.asarray(elements)
    nbr: list[list[int]] = [[] for _ in elements]
    for i, j, *_ in bonds:
        nbr[i].append(j)
        nbr[j].append(i)

    def turns(i: int) -> bool:
        if element[i] == 1 or sum(element[j] > 1 for j in nbr[i]) < 2:
            return False
        if len(nbr[i]) != 2:
            return True
        u, v = (x[j] - x[i] for j in nbr[i])
        cosine = u @ v / (np.linalg.norm(u) * np.linalg.norm(v))
        return bool(cosine >= np.cos(np.radians(LINEAR_DEGREES)))

    out = []
    for a in range(len(element)):
        for b in sorted(nbr[a]):
            if a < b and turns(a) and turns(b) and (side := _side(nbr, b, a)) is not None:
                mask = np.zeros(len(element), dtype=bool)
                mask[side] = True
                out.append((a, b, mask))
    return out


def projections(x: np.ndarray, bonds: list[tuple[int, int, np.ndarray]]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Coefficients ``c`` ``[T, N, 3]`` of four linear maps ``sum_i c_i . F_i`` of the forces:

    the lever-weighted torque ``(L_a Q_b - L_b Q_a) / (L_a + L_b)`` with ``L_s`` the sum of
    squared distances of side ``s`` from the axis (least noise for equal atomic force noise),
    the plain torque ``(Q_b - Q_a) / 2``, and the noise of each. The residual
    ``(Q_a + Q_b) / 2`` is the noise of the plain torque; equal atomic force noise reaches the
    lever-weighted one smaller by ``2 sqrt(L_a L_b) / (L_a + L_b)``.
    """
    lever, plain, lever_noise, plain_noise = (np.zeros((len(bonds), len(x), 3)) for _ in range(4))
    for t, (a, b, side) in enumerate(bonds):
        axis = (x[b] - x[a]) / np.linalg.norm(x[b] - x[a])
        arm = np.cross(axis, x - x[a])  # axis . (d x F) = (axis x d) . F
        squared = (arm**2).sum(-1)
        on_b, on_a = squared[side].sum(), squared[~side].sum()
        sign = np.where(side, 1.0, -1.0)[:, None]
        lever[t] = np.where(side, on_a, -on_b)[:, None] * arm / (on_a + on_b)
        plain[t], plain_noise[t] = 0.5 * sign * arm, 0.5 * arm
        lever_noise[t] = np.sqrt(on_a * on_b) / (on_a + on_b) * arm
    return lever, plain, lever_noise, plain_noise
