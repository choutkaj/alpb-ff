"""Prepared datasets (docs/DATA.md): gzipped JSON lines, a header and then one molecule per line."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from alpbff_train import REPO_ROOT
from alpbff_train.model import F64
from alpbff_train.typing import atom_types

_ID = re.compile(r'\{"id":"((?:[^"\\]|\\.)*)"')


ASH = "openff-gnn-am1bcc-1.0.0"
#: Charge model, as parameter files name it -> the field of a prepared record with its charges.
CHARGE_FIELD = {ASH: "charges_ash", "kekule.gasteiger": "charges_gasteiger", "kekule.eeq_graph": "charges_eeq_graph"}


class DataError(ValueError):
    """A dataset or split file that is missing or malformed."""


@dataclass
class Molecule:
    """One molecule: ``x`` ``[C, N, 3]`` nm, ``charges`` ``[N]`` e by charge model, mean solvent ``force``
    ``[C, N, 3]`` kJ/mol/nm or None, and per-conformer ``sources``. Energies in ``targets`` are kJ/mol."""

    id: str
    smiles: str
    elements: list[int]
    bonds: list[list[int | bool]]
    types: list[str]
    charges: dict[str, torch.Tensor]
    x: torch.Tensor
    force: torch.Tensor | None
    sources: list[dict[str, Any]]
    targets: dict[str, float | None]

    @classmethod
    def from_json(cls, obj: dict[str, Any], conformers: list[int] | None = None) -> Molecule:
        confs = obj["conformers"] if conformers is None else [obj["conformers"][c] for c in conformers]
        forces = [c["target"]["mean_force"] for c in confs if c.get("target")]
        if forces and len(forces) != len(confs):
            raise DataError(f"Molecule {obj['id']} has mean forces for only some conformers.")
        return cls(
            id=obj["id"],
            smiles=obj["smiles"],
            elements=obj["elements"],
            bonds=obj["bonds"],
            types=atom_types(obj["elements"], obj["formal_charges"], obj["bonds"]),
            charges={m: torch.tensor(obj[f], dtype=F64) for m, f in CHARGE_FIELD.items() if obj.get(f) is not None},
            x=torch.tensor([c["coords"] for c in confs], dtype=F64),
            force=torch.tensor(forces, dtype=F64) if forces else None,
            sources=[c.get("source") or {} for c in confs],
            targets=obj["targets"] or {},
        )

    def charge(self, model: str) -> torch.Tensor:
        """The charges of a charge model."""
        if model not in self.charges:
            raise DataError(f"Molecule {self.id} has no {model} charges.")
        return self.charges[model]

    def phase(self, name: str) -> list[int]:
        """Indices of the conformers of a FlexiSol phase (``"solv"`` or ``"gas"``)."""
        return [c for c, s in enumerate(self.sources) if s.get("phase") == name]


def data_dir() -> Path:
    """``$ALPBFF_DATA/prepared``."""
    root = os.environ.get("ALPBFF_DATA")
    if not root:
        raise DataError("ALPBFF_DATA is not set. It names the data directory described in docs/DATA.md.")
    return Path(root) / "prepared"


def read_objects(dataset: str, ids: Iterable[str] | None = None) -> Iterator[dict[str, Any]]:
    """The JSON objects of a dataset in file order; with ``ids`` only those molecules."""
    path = data_dir() / f"{dataset}.jsonl.gz"
    if not path.is_file():
        raise DataError(f"The dataset {path} does not exist.")
    wanted = None if ids is None else set(ids)
    with gzip.open(path, "rt", encoding="utf-8") as lines:
        next(lines)
        for line in lines:
            if wanted is not None:
                match = _ID.match(line)
                if match and match[1] not in wanted:
                    continue
            obj = json.loads(line)
            if wanted is None or obj["id"] in wanted:
                yield obj


def split(name: str, part: str) -> list[str]:
    """Ids of one part of ``splits/<name>.json``."""
    return json.loads((REPO_ROOT / "splits" / f"{name}.json").read_text(encoding="utf-8"))[part]


def rank(ids: Iterable[str], seed: str) -> list[str]:
    """``ids`` in the order of ``sha256("<seed>:<id>")``."""
    return sorted(sorted(set(ids)), key=lambda i: hashlib.sha256(f"{seed}:{i}".encode()).digest())


def holdout(ids: Iterable[str], fraction: float, seed: str) -> tuple[list[str], list[str]]:
    """``(kept, held out)``: the first ``round(fraction n)`` ids by :func:`rank` are held out."""
    order = rank(ids, seed)
    n = round(fraction * len(order))
    return sorted(order[n:]), sorted(order[:n])
