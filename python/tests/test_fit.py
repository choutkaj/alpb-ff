"""Parameter files, the loss and its gradient, and the optimiser on synthetic targets."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from alpbff_train import fit, golden
from alpbff_train.data import DataError, Molecule, holdout, rank
from alpbff_train.model import F64, evaluate, gradient
from alpbff_train.params import ParameterError, Parameters


def stage(**changes: object) -> fit.Stage:
    values = {
        "name": "test", "train": ["born_radius", "surface_tension", "born_scale", "energy_shift"], "prior": 0.01,
        "riniker": 0, "riniker_validation": 0, "torsion": 1.0, "score": {"force": 0.4, "torsion": 0.4, "dg": 0.2},
    }  # fmt: skip
    return fit.Stage(**{**values, **changes})  # type: ignore[arg-type]


def synthetic(truth: Parameters) -> fit.Data:
    """Molecules whose free energies and forces are those of the parameter set ``truth``."""
    out = []
    for m in (m for m in golden.read() if len(m["elements"]) <= 20):
        q = torch.tensor(m["charges"], dtype=F64)
        x = torch.tensor([m["positions_nm"]], dtype=F64, requires_grad=True)
        e = evaluate(x, q, truth.atoms(m["atom_types"]), truth.globals())["total"]
        targets = {"dg_exp": float(e.detach()[0]), "dg_exp_unc": 2.0}
        out.append(Molecule(m["id"], "", m["elements"], m["bonds"], m["atom_types"], {truth.charge_model: q}, x.detach(), -gradient(e, x), [{}], targets))
    ions = [m for m in out if round(float(m.charge(truth.charge_model).sum()))]
    neutral = [m for m in out if m not in ions]
    big = [m for m in neutral if len(m.elements) > 14]
    small = [m for m in neutral if m not in big]
    return fit.Data(
        {"train": small[::2], "validation": small[1::2]},
        {"train": big, "validation": big},
        {"train": ions, "validation": ions},
    )


def setup(params: Parameters, truth: Parameters, s: fit.Stage) -> tuple[fit.Space, dict[str, list[fit.Item]], dict[str, float]]:
    data = synthetic(truth)
    space = fit.Space(params, s, {params.entry(t) for m in data.training() for t in m.types})
    weights = {"dg": 1.0, "force": 1.0, "torsion": s.torsion, "ion": 1.0}
    return space, fit.make_items(data, space, params, weights), weights


def shifted(params: Parameters) -> Parameters:
    out = params.copy()
    out.types["O.dbl"]["born_radius_nm"] *= 1.05
    out.types["C"]["surface_tension_kj_per_mol_nm2"] += 1.0
    out.data["globals"]["born_scale"] *= 1.03
    out.data["globals"]["energy_shift_kj_per_mol"] += 2.0
    return out


def test_loss_gradient_matches_finite_differences() -> None:
    params = Parameters.load(golden.PARAMETERS)
    space, items, weights = setup(params, shifted(params), stage())
    z = 0.1 * torch.randn(len(space.names), dtype=F64, generator=torch.Generator().manual_seed(0))
    direction = torch.ones_like(z) / len(z) ** 0.5

    def loss(v: torch.Tensor) -> float:
        return sum(weights[t] * p for t, p in fit.shard_loss(space, items["train"], weights, v.tolist(), False)[0].items())

    terms, dz = fit.shard_loss(space, items["train"], weights, z.tolist(), True)
    assert all(terms[t] > 0 for t in fit.TERMS)
    h = 1e-5
    slope = (loss(z + h * direction) - loss(z - h * direction)) / (2 * h)
    assert slope == pytest.approx(float(torch.tensor(dz, dtype=F64) @ direction), rel=1e-6)


def test_terms_are_errors_relative_to_the_variance() -> None:
    params = Parameters.load(golden.PARAMETERS)
    space, items, weights = setup(params, params, stage())
    zero = [0.0] * len(space.names)
    assert all(v < 1e-20 for v in fit.shard_loss(space, items["train"], weights, zero, False)[0].values())
    for item in items["train"]:
        item.energy, item.gradient = 0.0, None if item.gradient is None else 2.0 * item.gradient
    terms = fit.shard_loss(space, items["train"], weights, zero, False)[0]
    assert terms["torsion"] == pytest.approx(0.25 * 4.0)  # the error equals the original target


def test_fit_recovers_known_parameters(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    params = Parameters.load(golden.PARAMETERS)
    truth = params.copy()
    truth.data["globals"]["energy_shift_kj_per_mol"] += 2.0
    truth.types["O.dbl"]["born_radius_nm"] *= 1.05
    monkeypatch.setattr(fit, "load", lambda *_: synthetic(truth))
    s = stage(train=["energy_shift", "born_radius"], keys=["O.dbl"], prior=0.0, max_iterations=10)
    fitted = fit.run_stage(params, s, tmp_path, workers=1)
    summary = json.loads((tmp_path / "test.summary.json").read_text())
    assert summary["score"] < 1e-6
    assert fitted.types["O.dbl"]["born_radius_nm"] == pytest.approx(truth.types["O.dbl"]["born_radius_nm"], rel=1e-4)
    recovered = fitted.globals()["energy_shift"] - params.globals()["energy_shift"]
    assert recovered == pytest.approx(2.0, rel=1e-2)
    assert fitted.types["N"] == params.types["N"]


def test_start_values_and_transforms() -> None:
    params = Parameters.load(golden.PARAMETERS)
    space, _, _ = setup(params, params, stage(train=["born_radius", "descreening", "surface_tension"]))
    assert torch.equal(space.values(torch.zeros(len(space.names), dtype=F64)), space.start)
    low = space.values(torch.full((len(space.names),), -50.0, dtype=F64))
    for (cls, _), v in zip(space.names, low.tolist(), strict=True):
        assert v > {"born_radius": params.globals()["born_offset"], "descreening": 0.0}.get(cls, -np.inf)


def test_untouched_type_keys_are_an_error() -> None:
    params = Parameters.load(golden.PARAMETERS)
    with pytest.raises(fit.FitError, match="F.minus"):
        fit.Space(params, stage(keys=["F.minus"]), {"C"})


def test_entries_fall_back_to_the_shorter_key(tmp_path: Path) -> None:
    params = Parameters.load(golden.PARAMETERS)
    assert params.entry("H.O.minus.loc") == "H.O"
    params.add_entries(["C.ar.minus"])
    assert params.types["C.ar.minus"] == {k: params.types["C.ar"][k] for k in params.types["C.ar.minus"]}
    with pytest.raises(ParameterError, match="Na.plus"):
        params.entry("Na.plus")
    params.save(tmp_path / "p.json")
    assert Parameters.load(tmp_path / "p.json").data == params.data


def test_holdout_is_the_head_of_the_ranking() -> None:
    ids = [f"m{i}" for i in range(20)]
    kept, held = holdout(ids, 0.1, "val:0")
    assert set(held) == set(rank(ids, "val:0")[:2]) and sorted(kept + held) == sorted(ids)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda d: d["types"]["C"].pop("descreening"), "types.C lacks"),
        (lambda d: d["types"]["C"].update(extra=1.0), "types.C has the unknown"),
        (lambda d: d["types"].update({"Xx": d["types"]["C"]}), "'Xx' is not"),
        (lambda d: d["types"].update({"C..ar": d["types"]["C"]}), "not an atom type"),
        (lambda d: d["types"]["C"].update(born_radius_nm=0.0095), "types.C.born_radius_nm is"),
        (lambda d: d["types"]["C"].update(sasa_radius_nm=-1), "types.C.sasa_radius_nm is"),
        (lambda d: d["types"]["C"].update(charge_surface_kj_per_mol_e2=float("nan")), "is nan"),
        (lambda d: d["globals"].update(born_scale=True), "globals.born_scale is True"),
        (lambda d: d["globals"].update(solvent_dielectric=0.5), "from 1 to 10000"),
        (lambda d: d["globals"].update(obc=[1.0, 0.8]), "three numbers"),
        (lambda d: d["globals"].update(obc=[1.0, 5.0, 4.85]), r"globals.obc\[1\]"),
        (lambda d: d.pop("charge_model"), "The file lacks"),
        (lambda d: d.update(name=" "), "name is empty"),
        (lambda d: d["provenance"].update(sources="x"), "list of texts"),
        (lambda d: d.update(version=4), "not alpb-ff/parameters version 5"),
    ],
)
def test_invalid_files_are_errors(change: Callable[[dict[str, Any]], object], message: str) -> None:
    data = Parameters.load(golden.PARAMETERS).data
    change(data)
    with pytest.raises(ParameterError, match=message):
        Parameters(data)


def test_repeated_fields_are_errors(tmp_path: Path) -> None:
    text = golden.PARAMETERS.read_text(encoding="utf-8")
    (tmp_path / "p.json").write_text(text.replace('"descreening"', '"descreening": 1, "descreening"', 1), encoding="utf-8")
    with pytest.raises(ParameterError, match="descreening.*repeated"):
        Parameters.load(tmp_path / "p.json")


def test_a_recipe_can_name_the_charge_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = golden.PARAMETERS.parent
    recipe = json.loads((folder / "recipe.json").read_text(encoding="utf-8"))
    recipe |= {"charge_model": "kekule.gasteiger", "start": str(folder / recipe["start"])}
    (tmp_path / "recipe.json").write_text(json.dumps(recipe), encoding="utf-8")
    monkeypatch.setattr(fit, "run_stage", lambda params, *_: params)
    assert fit.run_recipe(tmp_path / "recipe.json", tmp_path, 1).charge_model == "kekule.gasteiger"


def test_the_fit_uses_the_charges_of_the_sets_model() -> None:
    params = Parameters.load(golden.PARAMETERS)
    data = synthetic(params)
    for m in data.training() + data.dg["validation"]:
        m.charges["kekule.gasteiger"] = 2.0 * m.charge(params.charge_model)
    space = fit.Space(params, stage(), {params.entry(t) for m in data.training() for t in m.types})
    weights = dict.fromkeys(fit.TERMS, 1.0)
    ash = fit.make_items(data, space, params, weights)["train"]
    params.data["charge_model"] = "kekule.gasteiger"
    other = fit.make_items(data, space, params, weights)["train"]
    assert all(torch.equal(b.charge, 2.0 * a.charge) for a, b in zip(ash, other, strict=True))
    data.dg["train"][0].charges.pop("kekule.gasteiger")
    with pytest.raises(DataError, match="has no kekule.gasteiger charges"):
        fit.make_items(data, space, params, weights)


def test_fitted_files_do_not_keep_the_metadata_of_the_start(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    recipe = json.loads((golden.PARAMETERS.parent / "recipe.json").read_text(encoding="utf-8"))
    monkeypatch.setattr(fit, "run_stage", lambda params, *_: params)
    fitted = fit.run_recipe(golden.PARAMETERS.parent / "recipe.json", tmp_path, 1)
    start = Parameters.load(golden.PARAMETERS.parent / recipe["start"])
    assert fitted.data["name"] == recipe["name"] != start.data["name"]
    assert fitted.data["provenance"]["parent"] == start.data["name"]
    assert fitted.data["provenance"]["sources"] == recipe["provenance"]["sources"]
    Parameters(fitted.data)
