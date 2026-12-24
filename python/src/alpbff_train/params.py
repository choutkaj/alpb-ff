"""Parameter files: global values and one entry per atom type key (docs/MODEL.md, "Parameter files")."""

from __future__ import annotations

import copy
import json
import math
import re
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import torch

from alpbff_train.model import ATOM_FIELDS, F64

FORMAT = ("alpb-ff/parameters", 5)

#: Model name of each per-atom value -> its key in the file.
FILE_KEY = {
    "born_radius": "born_radius_nm",
    "descreening": "descreening",
    "sasa_radius": "sasa_radius_nm",
    "surface_tension": "surface_tension_kj_per_mol_nm2",
    "charge_surface": "charge_surface_kj_per_mol_e2",
}
#: Model name of each global value -> its key in the file.
GLOBAL_KEY = {
    "solvent_dielectric": "solvent_dielectric",
    "alpb_alpha": "alpb_alpha",
    "p16_zeta": "p16_zeta",
    "obc": "obc",
    "born_scale": "born_scale",
    "born_offset": "born_offset_nm",
    "probe_radius": "probe_radius_nm",
    "sasa_smoothing": "sasa_smoothing_nm",
    "energy_shift": "energy_shift_kj_per_mol",
}


_ELEMENTS = frozenset(
    "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb "
    "Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au "
    "Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og".split()
)
_QUALIFIERS = re.compile(r"(\.[A-Za-z0-9]+)*")
#: Least excess (nm) of a Born radius over the offset and of a sphere radius over the switch's half-width.
_GAP = 1e-3


class ParameterError(ValueError):
    """A parameter file that is malformed or does not cover an atom type."""


def _fields(where: str, found: Any, required: Iterable[str], optional: Iterable[str] = ()) -> None:
    if not isinstance(found, dict):
        raise ParameterError(f"{where} is not an object.")
    if missing := set(required) - set(found):
        raise ParameterError(f"{where} lacks {sorted(missing)}.")
    if unknown := set(found) - set(required) - set(optional):
        raise ParameterError(f"{where} has the unknown fields {sorted(unknown)}.")


def _within(where: str, value: Any, low: float, high: float) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high:
        raise ParameterError(f"{where} is {value!r}; it must be a number from {low:g} to {high:g}.")


def _text(where: str, value: Any) -> None:
    if not isinstance(value, str):
        raise ParameterError(f"{where} is not a text.")


def _check(data: Any) -> None:
    """The rules of docs/MODEL.md, "Parameter files"."""
    if not isinstance(data, dict) or (data.get("format"), data.get("version")) != FORMAT:
        raise ParameterError(f"The file is not {FORMAT[0]} version {FORMAT[1]}.")
    required = ("format", "version", "name", "charge_model", "provenance", "globals", "types")
    _fields("The file", data, required, ("description",))
    for key in ("name", "charge_model", "description"):
        _text(key, data.get(key, "-"))
        if key != "description" and not data[key].strip():
            raise ParameterError(f"{key} is empty.")
    source = data["provenance"]
    _fields("provenance", source, ("created", "method", "sources"), ("parent", "notes"))
    for key in ("created", "method", "parent", "notes"):
        _text(f"provenance.{key}", source.get(key, "-"))
    if not isinstance(source["sources"], list) or not all(isinstance(t, str) for t in source["sources"]):
        raise ParameterError("provenance.sources is not a list of texts.")

    g = data["globals"]
    _fields("globals", g, GLOBAL_KEY.values())
    if not isinstance(g["obc"], list) or len(g["obc"]) != 3:
        raise ParameterError("globals.obc is not a list of three numbers.")
    _within("globals.obc[0]", g["obc"][0], 0.0, 100.0)
    _within("globals.obc[2]", g["obc"][2], 0.0, 100.0)
    _within("globals.obc[1]", g["obc"][1], -100.0, 2.0 * math.sqrt(g["obc"][0] * g["obc"][2]))
    ranges = {
        "solvent_dielectric": (1.0, 1e4),
        "alpb_alpha": (0.0, 10.0),
        "p16_zeta": (0.0, 100.0),
        "born_scale": (0.1, 10.0),
        "born_offset_nm": (1e-4, 1.0),
        "probe_radius_nm": (0.0, 1.0),
        "sasa_smoothing_nm": (1e-3, 1.0),
        "energy_shift_kj_per_mol": (-1e4, 1e4),
    }
    for key, limits in ranges.items():
        _within(f"globals.{key}", g[key], *limits)
    ranges = {
        "born_radius_nm": (g["born_offset_nm"] + _GAP, 1.0),
        "descreening": (0.0, 100.0),
        "sasa_radius_nm": (max(g["sasa_smoothing_nm"] + _GAP - g["probe_radius_nm"], 0.0), 1.0),
        "surface_tension_kj_per_mol_nm2": (-1e3, 1e3),
        "charge_surface_kj_per_mol_e2": (-1e4, 1e4),
    }
    if not isinstance(data["types"], dict):
        raise ParameterError("types is not an object.")
    for key, entry in data["types"].items():
        element = key.split(".", 1)[0]
        if element not in _ELEMENTS or not _QUALIFIERS.fullmatch(key[len(element) :]):
            raise ParameterError(f"{key!r} is not an atom type key.")
        _fields(f"types.{key}", entry, FILE_KEY.values())
        for field, limits in ranges.items():
            _within(f"types.{key}.{field}", entry[field], *limits)


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out = dict(pairs)
    if len(out) != len(pairs):
        repeated = sorted({k for k, _ in pairs if sum(k == other for other, _ in pairs) > 1})
        raise ParameterError(f"The fields {repeated} are repeated.")
    return out


class Parameters:
    """A parameter file. ``data`` is its JSON object."""

    def __init__(self, data: dict[str, Any]) -> None:
        _check(data)
        self.data = data

    @classmethod
    def load(cls, path: str | Path) -> Parameters:
        return cls(json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=_unique))

    def save(self, path: str | Path) -> None:
        _check(self.data)
        text = json.dumps(self.data, indent=2, ensure_ascii=False) + "\n"
        Path(path).write_text(text, encoding="utf-8", newline="\n")

    def copy(self) -> Parameters:
        return Parameters(copy.deepcopy(self.data))

    @property
    def charge_model(self) -> str:
        return self.data["charge_model"]

    @property
    def types(self) -> dict[str, dict[str, float]]:
        return self.data["types"]

    def entry(self, type_key: str) -> str:
        """The key of the entry an atom of type ``type_key`` uses: the longest prefix that has one."""
        key = type_key
        while key not in self.types:
            if "." not in key:
                raise ParameterError(f"The parameter set has no entry for atom type {type_key}.")
            key = key.rsplit(".", 1)[0]
        return key

    def add_entries(self, keys: Sequence[str]) -> None:
        """Give each key without an entry a copy of the one it uses now."""
        for key in keys:
            if key not in self.types:
                self.types[key] = {k: self.types[self.entry(key)][k] for k in FILE_KEY.values()}

    def globals(self) -> dict[str, Any]:
        g = {name: self.data["globals"][key] for name, key in GLOBAL_KEY.items()}
        return {**g, "obc": tuple(g["obc"])}

    def atoms(self, type_keys: Sequence[str]) -> dict[str, torch.Tensor]:
        """The per-atom parameters of atoms with these type keys, each ``[N]``."""
        entries = [self.types[self.entry(k)] for k in type_keys]
        return {f: torch.tensor([float(e[FILE_KEY[f]]) for e in entries], dtype=F64) for f in ATOM_FIELDS}
