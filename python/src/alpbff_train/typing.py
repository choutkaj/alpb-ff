"""Atom types from elements, formal charges and bonds (docs/MODEL.md, "Atom types")."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

SYMBOL = {
    1: "H", 3: "Li", 5: "B", 6: "C", 7: "N", 8: "O", 9: "F", 11: "Na", 12: "Mg", 14: "Si", 15: "P", 16: "S",
    17: "Cl", 19: "K", 20: "Ca", 34: "Se", 35: "Br", 53: "I",
}  # fmt: skip

SINGLE, DOUBLE, TRIPLE, AROMATIC = "single", "double", "triple", "aromatic"


@dataclass
class _Atom:
    z: int
    charge: int
    bonds: list[tuple[int, str]] = field(default_factory=list)

    def has(self, *kinds: str) -> bool:
        return any(kind in kinds for _, kind in self.bonds)


def _qualifier(key: str) -> str:
    """The part of ``key`` from its ``.plus`` or ``.minus`` on, or the empty string."""
    parts = key.split(".")
    for i, part in enumerate(parts):
        if part in ("plus", "minus"):
            return "." + ".".join(parts[i:])
    return ""


def atom_types(
    elements: Sequence[int], formal_charges: Sequence[int], bonds: Sequence[Sequence[int | bool]]
) -> list[str]:
    """Type key per atom. ``bonds`` holds ``[i, j, order, aromatic]`` with order 1, 2, 3 or 4 (other)."""
    atoms = [_Atom(int(z), int(q)) for z, q in zip(elements, formal_charges, strict=True)]
    for i, j, order, aromatic in bonds:
        kind = AROMATIC if aromatic else {2: DOUBLE, 3: TRIPLE}.get(int(order), SINGLE)
        atoms[i].bonds.append((int(j), kind))
        atoms[j].bonds.append((int(i), kind))

    def around(center: int, but: int) -> list[tuple[_Atom, str]]:
        return [(atoms[k], kind) for k, kind in atoms[center].bonds if k != but]

    def end_oxygens(center: int, but: int) -> list[tuple[_Atom, str]]:
        return [(a, kind) for a, kind in around(center, but) if a.z == 8 and len(a.bonds) == 1]

    def nitrogen(i: int) -> str:
        n = atoms[i]
        # rule 1: the formal cation, and partners that share its charge across a carbon
        if n.charge == 1:
            return "N.plus"
        ring_lone_pair = n.has(AROMATIC) and len(n.bonds) == 2
        if n.charge == 0 and not n.has(DOUBLE, TRIPLE) and not ring_lone_pair:
            for c, _ in n.bonds:
                if atoms[c].z == 6 and any(
                    a.z == 7 and a.charge == 1 and kind in (DOUBLE, AROMATIC) for a, kind in around(c, i)
                ):
                    return "N.plus"
        if n.charge == -1:
            carbonyl = any(
                atoms[c].z in (6, 16) and any(kind == DOUBLE for _, kind in end_oxygens(c, i)) for c, _ in n.bonds
            )
            return "N.minus.am" if carbonyl else "N.minus"
        if n.has(TRIPLE):
            return "N.sp1"
        if n.has(AROMATIC):
            return "N.ar"
        if n.has(DOUBLE):
            return "N.dbl"
        return "N.conj" if any(atoms[k].has(DOUBLE, TRIPLE, AROMATIC) for k, _ in n.bonds) else "N"

    def oxygen(i: int) -> str:
        o = atoms[i]
        if len(o.bonds) == 1:
            center, kind = o.bonds[0]
            partners = end_oxygens(center, i)
            anion_partner = any(a.charge == -1 for a, _ in partners)
            if o.charge == -1 or (o.charge == 0 and kind == DOUBLE and anion_partner):
                if atoms[center].charge == 1:
                    return "O.minus.zw"
                shared = anion_partner or any(k == DOUBLE for _, k in partners)
                return "O.minus" if shared or atoms[center].charge != 0 else "O.minus.loc"
            if kind == DOUBLE:
                on_amide_anion = (
                    o.charge == 0
                    and atoms[center].z in (6, 16)
                    and any(a.z == 7 and a.charge == -1 for a, _ in around(center, i))
                )
                return "O.dbl.am" if on_amide_anion else "O.dbl"
        return "O.oh" if o.charge == 0 and any(atoms[k].z == 1 for k, _ in o.bonds) else "O"

    def heavy(i: int) -> str:
        a = atoms[i]
        if a.z == 7:
            return nitrogen(i)
        key = oxygen(i) if a.z == 8 else "C.ar" if a.z == 6 and a.has(AROMATIC) else SYMBOL[a.z]
        if not _qualifier(key):
            key += {1: ".plus", -1: ".minus"}.get(a.charge, "")
        return key

    def hydrogen(i: int) -> str:
        if len(atoms[i].bonds) != 1:
            return "H"
        k = atoms[i].bonds[0][0]
        if atoms[k].z not in (6, 7, 8, 16):
            return "H"
        return f"H.{SYMBOL[atoms[k].z]}{_qualifier(heavy(k))}"

    return [hydrogen(i) if a.z == 1 else heavy(i) for i, a in enumerate(atoms)]
