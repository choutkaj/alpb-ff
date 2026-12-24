"""The energy model: worked examples of docs/MODEL.md, invariances, derivatives, shared reference values."""

from __future__ import annotations

import itertools
import math
from pathlib import Path

import pytest
import torch

from alpbff_train import golden
from alpbff_train.model import (
    F64,
    TERMS,
    descreening_integral,
    electrostatic_size,
    evaluate,
    gradient,
    lebedev,
    surface_areas,
    switch,
)
from alpbff_train.params import Parameters

GLOBALS = {
    "solvent_dielectric": 78.5, "alpb_alpha": 0.571412, "p16_zeta": 1.028, "obc": (1.0, 0.8, 4.85), "born_scale": 1.0,
    "born_offset": 0.009, "probe_radius": 0.14, "sasa_smoothing": 0.03, "energy_shift": 0.0,
}  # fmt: skip
TWO_IONS = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]


def uniform(charges: list[float], points: list[list[float]], **values: float) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    fields = {"born_radius": 0.2, "descreening": 0.8, "sasa_radius": 0.17, "surface_tension": 0.0, "charge_surface": 0.0}
    atoms = {k: torch.full((len(charges),), values.get(k, v), dtype=F64) for k, v in fields.items()}
    x = torch.tensor([points], dtype=F64, requires_grad=True)
    return evaluate(x, torch.tensor(charges, dtype=F64), atoms, GLOBALS), x


def digits(value: torch.Tensor | float, printed: str) -> None:
    assert float(value) == pytest.approx(float(printed), rel=6e-12, abs=0.0)


def test_single_ion() -> None:
    out, _ = uniform([-1.0], [[0.0, 0.0, 0.0]], surface_tension=2.25936)
    digits(out["born_radii"][0, 0].detach(), "0.191")
    digits(out["generalized_born"].detach(), "-356.477350550")
    digits(out["alpb_shape"].detach(), "-2.47807823210")
    digits(out["sasa"][0, 0].detach(), "1.20989016275")
    digits(out["surface_tension"].detach(), "2.73357743811")


@pytest.mark.parametrize(
    ("charges", "born", "shape", "slope"),
    [
        ([1.0, -1.0], "-576.872418328", 0.0, "-135.307293109"),
        ([-1.0, -1.0], "-848.718857120", -3.88377849616, "136.450244248"),
    ],
)
def test_two_ions(charges: list[float], born: str, shape: float, slope: str) -> None:
    out, x = uniform(charges, TWO_IONS)
    digits(out["psi"][0, 0].detach(), "2.33660860220e-4")
    digits(out["born_radii"][0, 1].detach(), "0.191042622462")
    digits(out["generalized_born"].detach(), born)
    assert float(out["alpb_shape"].detach()) == pytest.approx(shape, rel=1e-11)
    g = gradient(out["total"], x)[0]
    digits(g[1, 0], slope)
    assert torch.allclose(g[0], -g[1], atol=1e-10)


def test_descreening_integral_and_size() -> None:
    g = descreening_integral(*(torch.tensor(v, dtype=F64) for v in (1.0, 0.191, 0.1528)))
    digits(g, "0.00244671057822")
    digits(electrostatic_size(torch.tensor([TWO_IONS], dtype=F64), torch.full((2,), 0.2, dtype=F64)), "0.510446872200")


def molecules() -> list[dict]:
    return golden.read()


def loaded(m: dict) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor], dict]:
    p = Parameters.load(golden.PARAMETERS)
    return (
        torch.tensor([m["positions_nm"]], dtype=F64, requires_grad=True),
        torch.tensor(m["charges"], dtype=F64),
        p.atoms(m["atom_types"]),
        p.globals(),
    )


CASES = [(m, golden.PARAMETERS) for m in golden.read()] + [
    (m, golden.EEQ_GRAPH_PARAMETERS) for m in golden.read_eeq_graph()
]


@pytest.mark.parametrize(("m", "path"), CASES, ids=lambda v: v["id"] if isinstance(v, dict) else v.stem)
def test_reference_values(m: dict, path: Path) -> None:
    now = golden.results(m, Parameters.load(path))
    assert now["atom_types"] == m["atom_types"]
    for t in TERMS:
        assert now["energies_kj_per_mol"][t] == pytest.approx(m["energies_kj_per_mol"][t], rel=1e-10, abs=1e-10)
    a, b = (torch.tensor(v["gradient_kj_per_mol_nm"], dtype=F64) for v in (now, m))
    assert float((a - b).abs().max()) <= 1e-8 * max(1.0, float(b.abs().max()))


def test_the_eeq_graph_file_has_every_molecule() -> None:
    assert len(golden.read_eeq_graph()) == len(golden.read())


@pytest.mark.parametrize("path", [golden.PARAMETERS, golden.EEQ_GRAPH_PARAMETERS], ids=lambda p: p.stem)
def test_reference_molecules_cover_every_parameter_entry(path: Path) -> None:
    p = Parameters.load(path)
    used = {p.entry(t) for m in molecules() for t in m["atom_types"]}
    assert set(p.types) - used <= {"F.minus"}  # no data set has a fluoride ion


def test_gradient_is_the_derivative_of_the_energy() -> None:
    x, q, atoms, g = loaded(max(molecules(), key=lambda m: len(m["elements"])))
    grad = gradient(evaluate(x, q, atoms, g)["total"], x)
    direction = torch.randn(x.shape, dtype=F64, generator=torch.Generator().manual_seed(1))
    direction /= direction.norm()
    h = 1e-5
    up, down = (float(evaluate(x.detach() + s * h * direction, q, atoms, g)["total"][0]) for s in (1, -1))
    assert (up - down) / (2 * h) == pytest.approx(float((grad * direction).sum()), rel=1e-6)


def test_translation_and_the_symmetry_of_the_grid() -> None:
    x, q, atoms, g = loaded(molecules()[-1])
    energy = float(evaluate(x, q, atoms, g)["total"].detach()[0])
    turn = torch.tensor([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=F64)
    moved = x.detach() @ turn.T + torch.tensor([0.7, -1.3, 2.1], dtype=F64)
    assert float(evaluate(moved, q, atoms, g)["total"][0]) == pytest.approx(energy, rel=1e-11)


def test_conformers_are_independent() -> None:
    x, q, atoms, g = loaded(molecules()[12])
    both = torch.cat([x, 1.01 * x]).detach()
    alone = [float(evaluate(c[None], q, atoms, g)["total"][0]) for c in both]
    assert evaluate(both, q, atoms, g)["total"].tolist() == pytest.approx(alone, rel=1e-13)


def test_surface_areas_match_the_plain_product() -> None:
    x, _, atoms, _ = loaded(molecules()[24])
    x, sphere, w = x.detach(), atoms["sasa_radius"] + 0.14, 0.03
    points, weights = lebedev()
    expected = []
    for i, r in enumerate(sphere):
        p = x[0, i] + r * points
        product = torch.ones(len(points), dtype=F64)
        for j in range(len(sphere)):
            if j != i:
                product *= switch((p - x[0, j]).norm(dim=-1) - sphere[j], w)
        expected.append(float(4 * math.pi * (r * r + w * w / 5) * (weights * product).sum()))
    assert surface_areas(x, sphere, w)[0].tolist() == pytest.approx(expected, rel=1e-11, abs=1e-13)


def test_second_derivatives() -> None:
    x, q, atoms, g = loaded(molecules()[1])
    names = ("born_radius", "descreening", "surface_tension")

    def forces(*values: torch.Tensor) -> torch.Tensor:
        y = x.detach().clone().requires_grad_(True)
        return gradient(evaluate(y, q, atoms | dict(zip(names, values, strict=True)), g)["total"], y, create_graph=True)

    values = tuple(atoms[n].clone().requires_grad_(True) for n in names)
    assert torch.autograd.gradcheck(forces, values, eps=1e-6, atol=1e-4, rtol=1e-4)


def test_lebedev_grid_integrates_low_degrees() -> None:
    points, weights = lebedev()
    assert float(weights.sum()) == pytest.approx(1.0, abs=1e-14)
    for a, b in itertools.combinations_with_replacement(range(3), 2):
        assert float((weights * points[:, a] * points[:, b]).sum()) == pytest.approx((a == b) / 3, abs=1e-14)
