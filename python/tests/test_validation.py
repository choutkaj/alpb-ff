"""Baseline, torsional projections and statistics of the validation."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from alpbff_train import golden, validation
from alpbff_train.baselines import gbsa_obc2
from alpbff_train.model import F64, evaluate, gradient
from alpbff_train.params import Parameters
from alpbff_train.torsions import projections, rotatable_bonds

FIXTURE = Path(__file__).with_name("gbsa_obc_fixture.json")


def test_obc2_matches_the_openmm_validated_values() -> None:
    data = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert data["solvent_dielectric"] == 78.5 and data["born_offset"] == 0.009
    for case in data["cases"]:
        x = torch.tensor([case["positions"]], dtype=F64, requires_grad=True)
        e = gbsa_obc2(x, *(torch.tensor(case[k], dtype=F64) for k in ("charge", "radius", "scale")), surface_tension=0.0)
        assert float(e.detach()) == pytest.approx(case["energy"], rel=1e-10)
        torch.testing.assert_close(-gradient(e, x)[0], torch.tensor(case["forces"], dtype=F64), rtol=1e-8, atol=1e-7)


def flexible() -> dict:
    return next(m for m in golden.read() if m["id"] == "flexisol:glyphosate")


def test_rotatable_bonds() -> None:
    m = flexible()  # O=P(O)(O)CNCC(=O)O: P-C, C-N, N-C, C-C
    bonds = rotatable_bonds(m["elements"], m["bonds"], np.array(m["positions_nm"]))
    names = sorted("".join(sorted("CNOP"[(6, 7, 8, 15).index(m["elements"][i])] for i in b[:2])) for b in bonds)
    assert names == ["CC", "CN", "CN", "CP"]
    nitrile = next(m for m in golden.read() if "N.sp1" in m["atom_types"])
    assert all(
        "N.sp1" not in (nitrile["atom_types"][a], nitrile["atom_types"][b])
        for a, b, _ in rotatable_bonds(nitrile["elements"], nitrile["bonds"], np.array(nitrile["positions_nm"]))
    )


def test_projected_force_is_the_torsional_derivative() -> None:
    m, params = flexible(), Parameters.load(golden.PARAMETERS)
    x0, q, atoms, g = np.array(m["positions_nm"]), torch.tensor(m["charges"], dtype=F64), params.atoms(m["atom_types"]), params.globals()
    bonds = rotatable_bonds(m["elements"], m["bonds"], x0)

    def energy(x: np.ndarray) -> float:
        return float(evaluate(torch.tensor(x[None]), q, atoms, g)["total"][0])

    x = torch.tensor(x0[None], requires_grad=True)
    force = -gradient(evaluate(x, q, atoms, g)["total"], x)[0].numpy()
    lever, plain, lever_noise, residual = (np.einsum("tni,ni->t", c, force) for c in projections(x0, bonds))
    h = 1e-5
    for t, (a, b, side) in enumerate(bonds):
        axis, v = (x0[b] - x0[a]) / np.linalg.norm(x0[b] - x0[a]), x0 - x0[a]

        def turned(angle: float) -> np.ndarray:
            r = v * math.cos(angle) + np.cross(axis, v) * math.sin(angle) + np.outer(v @ axis, axis) * (1 - math.cos(angle))
            return np.where(side[:, None], r + x0[a], x0)

        slope = (energy(turned(h)) - energy(turned(-h))) / (2 * h)
        # turning b's side alone measures Q_b; Q_a differs because the grid is fixed in space
        assert plain[t] + residual[t] == pytest.approx(-slope, rel=1e-5, abs=1e-5)
        assert abs(lever[t] - plain[t]) <= abs(residual[t]) + 1e-12
        assert abs(lever_noise[t]) <= abs(residual[t]) + 1e-12


def test_noise_of_the_torque_estimates() -> None:
    m, rng = flexible(), np.random.default_rng(0)
    x = np.array(m["positions_nm"])
    maps = projections(x, rotatable_bonds(m["elements"], m["bonds"], x))
    force = rng.normal(size=(20_000, *x.shape))
    lever, plain, lever_noise, plain_noise = (np.einsum("tni,sni->st", c, force).std(0) for c in maps)
    np.testing.assert_allclose(lever_noise, lever, rtol=0.03)
    np.testing.assert_allclose(plain_noise, plain, rtol=0.03)
    assert (lever <= plain * 1.03).all()


def test_statistics() -> None:
    rows = np.array([[1.0, 4.0, 2.0, 1.0, 3.0], [3.0, 12.0, 6.0, 3.0, 3.0]])
    assert validation.statistic("riniker/force", rows) == pytest.approx(0.5)
    dg = np.array([[1.0, 2.0], [5.0, 2.0]])
    assert validation.statistic("freesolv", dg) == pytest.approx(2.0)
    assert validation.interval("freesolv", dg) == [1.0, 3.0]
    assert validation.interval("freesolv", dg, dg) == [0.0, 0.0]


def test_summary_reports_paired_differences() -> None:
    results = {"obc2": {"freesolv": {"a": [1.0, 0.0], "b": [3.0, 0.0]}}, "new": {"freesolv": {"b": [1.0, 0.0], "a": [0.0, 0.0]}}}
    entry = validation.summarise(results, "obc2")["freesolv"]["models"]["new"]
    assert entry["value"] == 0.5 and entry["difference"] == -1.5 and entry["difference_interval"] == [-2.0, -1.0]
    assert "| new | 0.500" in validation.markdown(validation.summarise(results, "obc2"), "obc2")


def test_flexisol_single_conformers_reduce_to_the_energy() -> None:
    m = type("M", (), {"sources": [{"phase": "solv", "el_r2scan_3c": 5.0}, {"phase": "gas", "el_r2scan_3c": 3.0}]})()
    m.phase = lambda name: [c for c, s in enumerate(m.sources) if s["phase"] == name]
    assert validation.flexisol(m, np.array([-10.0])) == pytest.approx(-8.0)


def test_a_run_needs_an_empty_directory(tmp_path: Path) -> None:
    (tmp_path / "old.json").write_text("{}", encoding="utf-8")
    with pytest.raises(validation.ValidationError, match="not empty"):
        validation.run({}, tmp_path)


def test_models_need_the_tests_of_the_reference() -> None:
    results = {"obc2": {"freesolv": {"a": [1.0, 0.0]}}, "new": {"blind/force": {"a": [1.0, 1.0, 1.0, 1.0, 3.0]}}}
    with pytest.raises(validation.ValidationError, match="blind/force"):
        validation.summarise(results, "obc2")
