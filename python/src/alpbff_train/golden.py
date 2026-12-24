"""``fixtures/golden.json``: molecules with their atom types, energies and gradients under
``params/alpb-ff.json``. ``kekule-alpb`` holds a copy and must reproduce it from the
molecular graph on (docs/MODEL.md, "Reference values")."""

from __future__ import annotations

import json
from typing import Any

import torch

from alpbff_train import REPO_ROOT
from alpbff_train.model import F64, TERMS, evaluate, gradient
from alpbff_train.params import Parameters
from alpbff_train.typing import atom_types

PATH = REPO_ROOT / "fixtures" / "golden.json"
PARAMETERS = REPO_ROOT / "params" / "alpb-ff.json"


def read() -> list[dict[str, Any]]:
    return json.loads(PATH.read_text(encoding="utf-8"))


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
    """Recompute the file for the molecules it lists."""
    params = Parameters.load(PARAMETERS)
    molecules = [m | results(m, params) for m in read()]
    lines = ",\n".join(json.dumps(m, separators=(",", ":")) for m in molecules)
    PATH.write_text(f"[\n{lines}\n]\n", encoding="utf-8", newline="\n")
