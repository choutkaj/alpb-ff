"""``fixtures/golden.json``: molecules with their atom types, energies and gradients under
``params/alpb-ff.json``, and ``golden-eeq-graph.json``: the same molecules with EEQ-graph charges
under ``params/alpb-ff-eeq-graph.json``. ``kekule-alpb`` holds copies and must reproduce them from
the molecular graph on (docs/MODEL.md, "Reference values")."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from alpbff_train import REPO_ROOT
from alpbff_train.model import F64, TERMS, evaluate, gradient
from alpbff_train.params import Parameters
from alpbff_train.typing import atom_types

PATH = REPO_ROOT / "fixtures" / "golden.json"
PARAMETERS = REPO_ROOT / "params" / "alpb-ff.json"
EEQ_GRAPH_PATH = REPO_ROOT / "fixtures" / "golden-eeq-graph.json"
EEQ_GRAPH_PARAMETERS = REPO_ROOT / "params" / "alpb-ff-eeq-graph.json"


def read() -> list[dict[str, Any]]:
    return json.loads(PATH.read_text(encoding="utf-8"))


def read_eeq_graph() -> list[dict[str, Any]]:
    """The molecules of ``golden.json`` with the charges and results of the EEQ-graph file."""
    other = json.loads(EEQ_GRAPH_PATH.read_text(encoding="utf-8"))
    return [m | o for m, o in zip(read(), other, strict=True) if m["id"] == o["id"]]


def results(molecule: dict[str, Any], params: Parameters) -> dict[str, Any]:
    """The computed fields of one molecule: types, energies (kJ/mol) and the gradient (kJ/mol/nm)."""
    types = atom_types(molecule["elements"], molecule["formal_charges"], molecule["bonds"])
    x = torch.tensor([molecule["positions_nm"]], dtype=F64, requires_grad=True)
    out = evaluate(x, torch.tensor(molecule["charges"], dtype=F64), params.atoms(types), params.globals())
    return {
        "atom_types": types,
        "energies_kj_per_mol": {t: float(out[t].detach()[0]) for t in TERMS},
        "gradient_kj_per_mol_nm": gradient(out["total"], x)[0].tolist(),
    }


def write() -> None:
    """Recompute both files for the molecules and charges they list."""
    params = Parameters.load(PARAMETERS)
    _save(PATH, [m | results(m, params) for m in read()])
    params = Parameters.load(EEQ_GRAPH_PARAMETERS)
    fields = ("id", "charges", "energies_kj_per_mol", "gradient_kj_per_mol_nm")
    molecules = [m | results(m, params) for m in read_eeq_graph()]
    _save(EEQ_GRAPH_PATH, [{f: m[f] for f in fields} for m in molecules])


def _save(path: Path, molecules: list[dict[str, Any]]) -> None:
    lines = ",\n".join(json.dumps(m, separators=(",", ":")) for m in molecules)
    path.write_text(f"[\n{lines}\n]\n", encoding="utf-8", newline="\n")
