"""The tests of docs/PROTOCOL.md for parameter sets and baselines.

The per-molecule numbers go to ``<out>/<model>.json``, the statistics with 95 % bootstrap
intervals over molecules, paired for differences, to ``summary.json`` and ``summary.md``. Tests named ``set/quantity``
compare forces (relative RMSE); the others compare free energies (MAE).
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch

from alpbff_train.baselines import AtomCounts, obc2
from alpbff_train.data import ASH, Molecule, rank, read_objects, split
from alpbff_train.model import evaluate, gradient
from alpbff_train.params import Parameters
from alpbff_train.torsions import projections, rotatable_bonds


class ValidationError(ValueError):
    """An evaluation that cannot be run or compared."""


Energy = Callable[[Molecule, torch.Tensor], torch.Tensor]

RESAMPLES = 10_000
#: Ranks of the training part of splits/riniker.json that form the blind sets.
BLIND = {1: slice(5000, 6000), 2: slice(6000, 7000)}
#: Molar gas constant (kJ/mol/K) times 298.15 K.
KT = 0.00831446261815324 * 298.15


def is_baseline(path: str) -> bool:
    return path.partition(":")[0] == "obc2"


def model(path: str) -> Energy:
    """The energy function of a parameter file, with its own charge model, or of the baseline
    ``"obc2"`` with Ash charges or ``"obc2:<charge model>"``."""
    if is_baseline(path):
        charge_model = path.partition(":")[2] or ASH
        return lambda m, x: obc2(m, x, charge_model)
    params = Parameters.load(path)
    g = params.globals()
    return lambda m, x: evaluate(x, m.charge(params.charge_model), params.atoms(m.types), g)["total"]


def flexisol(m: Molecule, w: np.ndarray) -> float:
    """FlexiSol's ensemble free energy: Boltzmann means of ``E + W`` in solution minus ``E`` in the gas phase."""

    def electronic(phase: str) -> np.ndarray:
        return np.array([m.sources[c]["el_r2scan_3c"] for c in m.phase(phase)])

    gas = electronic("gas")
    solution = electronic("solv") - gas.min() + w
    gas = gas - gas.min()

    def mean(e: np.ndarray) -> float:
        p = np.exp(-(e - e.min()) / KT)
        return float((p * e).sum() / p.sum())

    return mean(solution) - mean(gas)


def force_sums(m: Molecule, force: np.ndarray, x: np.ndarray) -> dict[str, list[float]]:
    """``[sum (p - t)^2, sum t^2, sum p t, sum p^2, n]`` for atomic forces and, for molecules with
    rotatable bonds, for both torque estimates; the ``-noise`` entries hold the reference's noise in them."""
    assert m.force is not None
    target = m.force.numpy()

    def sums(p: np.ndarray, t: np.ndarray) -> list[float]:
        return [float(v) for v in (((p - t) ** 2).sum(), (t**2).sum(), (p * t).sum(), (p**2).sum(), t.size)]

    out = {"force": sums(force, target)}
    if bonds := rotatable_bonds(m.elements, m.bonds, x[0]):
        maps = np.stack([projections(xc, bonds) for xc in x])  # [C, 4, T, N, 3]
        p, t = (np.einsum("cktni,cni->kct", maps, f) for f in (force, target))
        names = ("torsion", "torsion-plain", "torsion-noise", "torsion-plain-noise")
        out |= {name: sums(p[k], t[k]) for k, name in enumerate(names)}
    return out


def predict(models: Mapping[str, Energy], test: str, m: Molecule) -> dict[str, dict[str, list[float]]]:
    """Per model, the numbers of molecule ``m`` in each test it belongs to."""
    out: dict[str, dict[str, list[float]]] = {}
    for name, energy in models.items():
        if m.force is not None:
            x = m.x.clone().requires_grad_(True)
            sums = force_sums(m, -gradient(energy(m, x), x).numpy(), m.x.numpy())
            out[name] = {f"{test}/{k}": v for k, v in sums.items()}
            continue
        with torch.no_grad():
            if test == "flexisol":
                value = flexisol(m, energy(m, m.x[m.phase("solv")]).numpy())
            else:
                value = float(energy(m, m.x[:1])[0])
        out[name] = {test: [value, float(m.targets["dg_exp"])]}  # type: ignore[arg-type]
    return out


def test_molecules(blind: int | None) -> Iterator[tuple[str, Molecule]]:
    """``(test, molecule)`` of one blind set only, or of every other test set."""
    if blind:
        for obj in read_objects("riniker-train", rank(split("riniker", "train"), "0")[BLIND[blind]]):
            yield "blind", Molecule.from_json(obj)
        return
    for obj in read_objects("riniker-test"):
        yield "riniker", Molecule.from_json(obj)
    for name in ("freesolv", "solprop", "flexisol", "ions"):
        for obj in read_objects(name, split(name, "test")):
            m = Molecule.from_json(obj)
            if name == "ions":
                yield ("ions-computed" if m.id.startswith("d2a:") else "ions-experimental"), m
            elif name != "flexisol" or (m.phase("solv") and m.phase("gas")):
                yield name, m


_MODELS: dict[str, Energy] = {}


def _init(sets: dict[str, str]) -> None:
    torch.set_num_threads(1)
    _MODELS.update({n: model(p) for n, p in sets.items()})


def _task(job: tuple[str, Molecule]) -> tuple[str, dict[str, dict[str, list[float]]]]:
    return job[1].id, predict(_MODELS, *job)


def statistic(test: str, rows: np.ndarray) -> np.ndarray:
    """Relative RMSE (force tests) or MAE of ``rows`` ``[..., molecules, columns]``."""
    if "/" in test:
        return np.sqrt(rows[..., 0].sum(-1) / rows[..., 1].sum(-1))
    return np.abs(rows[..., 0] - rows[..., 1]).mean(-1)


def interval(test: str, a: np.ndarray, b: np.ndarray | None = None) -> list[float]:
    """95 % bootstrap interval over molecules of the statistic of ``a``, or of ``a`` minus ``b``."""
    rng = np.random.default_rng(0)
    values = []
    for _ in range(RESAMPLES // 500):
        i = rng.integers(0, len(a), size=(500, len(a)))
        values.append(statistic(test, a[i]) - (0.0 if b is None else statistic(test, b[i])))
    return [float(v) for v in np.percentile(np.concatenate(values), [2.5, 97.5])]


def summarise(results: Mapping[str, Mapping[str, Mapping[str, list[float]]]], reference: str) -> dict[str, Any]:
    """Per test and model: value, interval, and the paired difference from ``reference``."""
    out: dict[str, Any] = {}
    for name, tests in results.items():
        if unknown := set(tests) - set(results[reference]):
            raise ValidationError(f"Model {name} has the tests {sorted(unknown)}, which {reference} lacks.")
    for test, base in results[reference].items():
        if test.endswith("noise"):
            continue
        ids = sorted(base)
        ref = np.array([base[i] for i in ids])
        out[test] = {"molecules": len(ids), "models": {}}
        if "/torsion" in test:
            noise = results[reference][test + "-noise"]
            out[test]["reference_noise"] = math.sqrt(sum(noise[i][1] for i in ids) / ref[:, 1].sum())
        for name, tests in results.items():
            if test not in tests:
                continue
            rows = np.array([tests[test][i] for i in ids])
            e: dict[str, Any] = {"value": float(statistic(test, rows)), "interval": interval(test, rows)}
            if "/" in test:
                e["correlation"] = float(rows[:, 2].sum() / math.sqrt(rows[:, 1].sum() * rows[:, 3].sum()))
            else:
                error = rows[:, 0] - rows[:, 1]
                e |= {"rmse": float(np.sqrt((error**2).mean())), "mean_signed_error": float(error.mean())}
            if name != reference:
                e["difference"] = e["value"] - float(statistic(test, ref))
                e["difference_interval"] = interval(test, rows, ref)
            out[test]["models"][name] = e
    return out


def markdown(summary: Mapping[str, Any], reference: str) -> str:
    """The summary as one Markdown table per test."""
    lines: list[str] = []
    for test, block in summary.items():
        forces = "/" in test
        lines += [f"### {test}: {block['molecules']} molecules, {'relative RMSE' if forces else 'MAE (kJ/mol)'}", ""]
        lines += [f"| model | value | {'correlation' if forces else 'mean signed error'} | minus {reference} |", "|---|---|---|---|"]
        for name, e in block["models"].items():
            extra = f"{e['correlation']:.3f}" if forces else f"{e['mean_signed_error']:+.2f}"
            value = f"{e['value']:.3f} [{e['interval'][0]:.3f}, {e['interval'][1]:.3f}]"
            d = ""
            if "difference" in e:
                lo, hi = e["difference_interval"]
                d = f"{e['difference']:+.3f} [{lo:+.3f}, {hi:+.3f}]"
            lines.append(f"| {name} | {value} | {extra} | {d} |")
        lines.append("")
    return "\n".join(lines)


def run(sets: Mapping[str, str], out: Path, *, reference: str = "obc2", workers: int = 1, blind: int | None = None) -> str:
    """Evaluate ``sets`` (name to parameter file) next to the baselines into the new directory
    ``out`` and return the tables. ``summary.json`` names each file with its SHA-256."""
    if out.exists() and any(out.iterdir()):
        raise ValidationError(f"The output directory {out} is not empty.")
    out.mkdir(parents=True, exist_ok=True)
    files = {
        n: {"baseline": p} if is_baseline(p) else {"file": Path(p).name, "sha256": hashlib.sha256(Path(p).read_bytes()).hexdigest()}
        for n, p in sets.items()
    }
    sets = {"obc2": "obc2", **sets}
    results: dict[str, dict[str, dict[str, list[float]]]] = {n: {} for n in sets}
    jobs = list(test_molecules(blind))
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(sets,)) as pool:
        for mol, by_model in pool.map(_task, jobs, chunksize=8):
            for name, tests in by_model.items():
                for test, value in tests.items():
                    results[name].setdefault(test, {})[mol] = value
    if not blind:
        regression = AtomCounts([Molecule.from_json(o) for o in read_objects("freesolv", split("freesolv", "train"))])
        counts = results["atom-counts"] = {}
        for test, m in jobs:
            if test in ("freesolv", "solprop", "flexisol"):
                counts.setdefault(test, {})[m.id] = [regression(m), float(m.targets["dg_exp"])]  # type: ignore[arg-type]
    for name, tests in results.items():
        (out / f"{name}.json").write_text(json.dumps(tests), encoding="utf-8")
    summary = summarise(results, reference)
    text = json.dumps({"blind": blind, "reference": reference, "sets": files, "tests": summary}, indent=1)
    (out / "summary.json").write_text(text, encoding="utf-8")
    text = markdown(summary, reference)
    (out / "summary.md").write_text(text + "\n", encoding="utf-8")
    return text
