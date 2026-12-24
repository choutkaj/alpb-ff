"""Fitting the parameters (docs/REPORT.md): the recipe ``params/recipe.json``, stage by stage.

A stage minimises, with L-BFGS over normalised variables ``z`` (``z = 0`` is its start),

    L = L_dg + L_force + L_torsion + L_ion + w_prior mean(z^2)

where each data term is a mean square error divided by the variance of its training
targets, and keeps the point with the lowest validation score.
"""

from __future__ import annotations

import json
import math
import random
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import torch

from alpbff_train.data import Molecule, holdout, rank, read_objects, split
from alpbff_train.model import ATOM_FIELDS, F64, evaluate, gradient
from alpbff_train.params import FILE_KEY, GLOBAL_KEY, Parameters
from alpbff_train.torsions import projections, rotatable_bonds

#: Transform and prior width (one unit of ``z``) of every trainable class. ``log`` values stay
#: positive; the Born radius stays above the Born offset.
WIDTHS: dict[str, tuple[str, float]] = {
    "born_radius": ("log", 0.15),
    "descreening": ("log", 0.2),
    "surface_tension": ("linear", 2.0),
    "charge_surface": ("linear", 20.0),
    "born_scale": ("log", 0.1),
    "probe_radius": ("log", 0.25),
    "energy_shift": ("linear", 4.0),
}
TERMS = ("dg", "force", "torsion", "ion")


class FitError(ValueError):
    """A recipe or data set that cannot be fitted."""


@dataclass
class Stage:
    """One stage of the recipe. Unused terms have weight 0."""

    name: str
    train: list[str]  # parameter classes
    prior: float
    riniker: int  # training molecules of the mean-force data, two conformers each
    riniker_validation: int
    torsion: float  # weight of L_torsion
    score: dict[str, float]  # weights of the validation score, relative to the start
    keys: list[str] | None = None  # type keys to train; all that the training data use if None
    ions: list[str] = field(default_factory=list)  # id prefixes of the ion sources
    start: dict[str, float] = field(default_factory=dict)  # global values to start from
    freeze: list[str] = field(default_factory=list)  # "class[key]" held at the start
    max_iterations: int = 80
    validate_every: int = 5
    patience: int = 4


@dataclass
class Item:
    """A molecule's contribution to one or more loss terms; ``scale`` is each term's factor."""

    entries: torch.Tensor  # [N] row of each atom in the parameter tables
    charge: torch.Tensor
    x: torch.Tensor
    scale: dict[str, float]
    energy: float = 0.0
    gradient: torch.Tensor | None = None
    projection: list[torch.Tensor] | None = None  # per conformer [T, N, 3]

    @property
    def cost(self) -> float:
        return self.x.shape[0] * self.x.shape[1] ** 2 * (3.0 if self.gradient is not None else 1.0)


class Space:
    """The trainable values of a parameter set as functions of a flat ``z``."""

    def __init__(self, params: Parameters, stage: Stage, used: set[str]) -> None:
        self.keys = sorted(params.types)
        self.row = {k: i for i, k in enumerate(self.keys)}
        self.globals = params.globals()
        self.table = {f: torch.tensor([params.types[k][FILE_KEY[f]] for k in self.keys], dtype=F64) for f in ATOM_FIELDS}
        self.names: list[tuple[str, str | None]] = []
        for cls in stage.train:
            if cls in GLOBAL_KEY:
                self.names.append((cls, None))
                continue
            wanted = used if stage.keys is None else set(stage.keys)
            if wanted - used:
                raise FitError(f"No training atom uses the type keys {sorted(wanted - used)}.")
            self.names += [(cls, k) for k in self.keys if k in wanted and f"{cls}[{k}]" not in stage.freeze]
        self.start = torch.tensor([self._start(c, k) for c, k in self.names], dtype=F64)
        self.floor = torch.tensor([self.globals["born_offset"] if c == "born_radius" else 0.0 for c, _ in self.names], dtype=F64)
        self.width = torch.tensor([WIDTHS[c][1] for c, _ in self.names], dtype=F64)
        self.log = torch.tensor([WIDTHS[c][0] == "log" for c, _ in self.names])

    def _start(self, cls: str, key: str | None) -> float:
        return float(self.globals[cls] if key is None else self.table[cls][self.row[key]])

    def values(self, z: torch.Tensor) -> torch.Tensor:
        step = self.width * z
        grown = self.start + (self.start - self.floor) * torch.expm1(torch.where(self.log, step, torch.zeros_like(step)))
        return torch.where(self.log, grown, self.start + step)

    def assemble(self, v: torch.Tensor) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        """The parameter tables and globals with the trainable values ``v`` filled in."""
        table, g = dict(self.table), dict(self.globals)
        for cls in {c for c, _ in self.names}:
            at = [i for i, (c, _) in enumerate(self.names) if c == cls]
            if self.names[at[0]][1] is None:
                g[cls] = v[at[0]]
            else:
                rows = torch.tensor([self.row[self.names[i][1]] for i in at])  # type: ignore[index]
                table[cls] = table[cls].index_put((rows,), v[torch.tensor(at)])
        return table, g

    def write(self, params: Parameters, z: torch.Tensor) -> Parameters:
        out = params.copy()
        for (cls, key), v in zip(self.names, self.values(z).tolist(), strict=True):
            if key is None:
                out.data["globals"][GLOBAL_KEY[cls]] = v
            else:
                out.types[key][FILE_KEY[cls]] = v
        return out


def item_loss(item: Item, table: Mapping[str, torch.Tensor], g: Mapping[str, Any], grad: bool) -> dict[str, torch.Tensor]:
    """The item's share of each loss term."""
    atoms = {f: t[item.entries] for f, t in table.items()}
    if item.gradient is None:
        energy = evaluate(item.x, item.charge, atoms, g)["total"][0]
        return {t: s * (energy - item.energy) ** 2 for t, s in item.scale.items()}
    x = item.x.clone().requires_grad_(True)
    residual = gradient(evaluate(x, item.charge, atoms, g)["total"], x, create_graph=grad) - item.gradient
    out = {"force": item.scale["force"] * (residual**2).sum()}
    if item.projection is not None and "torsion" in item.scale:
        torque = [torch.einsum("tni,ni->t", c, r) for c, r in zip(item.projection, residual, strict=True)]
        out["torsion"] = item.scale["torsion"] * torch.cat(torque).square().sum()
    return out


def shard_loss(
    space: Space, items: Sequence[Item], weights: Mapping[str, float], z: Sequence[float], grad: bool
) -> tuple[dict[str, float], list[float]]:
    """Sum of the loss terms over ``items`` and, with ``grad``, ``d(weighted loss)/dz``."""
    zt = torch.tensor(z, dtype=F64, requires_grad=grad)
    v = space.values(zt)
    leaf = v.detach().requires_grad_(grad)
    total = dict.fromkeys(TERMS, 0.0)
    for item in items:
        with torch.set_grad_enabled(grad or item.gradient is not None):
            table, g = space.assemble(leaf)
            parts = item_loss(item, table, g, grad)
        for t, part in parts.items():
            total[t] += float(part.detach())
        if grad:
            sum(weights[t] * part for t, part in parts.items()).backward()  # type: ignore[union-attr]
    if not grad:
        return total, []
    (dz,) = torch.autograd.grad(v, zt, leaf.grad if leaf.grad is not None else torch.zeros_like(leaf))
    return total, dz.tolist()


_SHARD: dict[str, Any] = {}


def _init(space: Space, sets: dict[str, list[Item]], weights: dict[str, float]) -> None:
    torch.set_num_threads(1)
    _SHARD.update(space=space, sets=sets, weights=weights)


def _run(which: str, z: list[float], grad: bool) -> tuple[dict[str, float], list[float]]:
    return shard_loss(_SHARD["space"], _SHARD["sets"][which], _SHARD["weights"], z, grad)


class Loss:
    """The loss over the training or validation items, evaluated by worker processes that each hold a fixed share."""

    def __init__(self, space: Space, sets: Mapping[str, Sequence[Item]], weights: dict[str, float], prior: float, workers: int) -> None:
        self.space, self.weights, self.prior = space, weights, prior
        shards: list[dict[str, list[Item]]] = [{s: [] for s in sets} for _ in range(workers)]
        for name, items in sets.items():
            load = [0.0] * workers
            for item in sorted(items, key=lambda i: -i.cost):
                w = load.index(min(load))
                shards[w][name].append(item)
                load[w] += item.cost
        self.pools = [ProcessPoolExecutor(1, initializer=_init, initargs=(space, s, weights)) for s in shards]

    def __call__(self, which: str, z: torch.Tensor, grad: bool) -> tuple[dict[str, float], torch.Tensor]:
        jobs = [p.submit(_run, which, z.tolist(), grad) for p in self.pools]
        results = [j.result() for j in jobs]
        terms = {t: sum(r[0][t] for r in results) for t in TERMS}
        terms["prior"] = float((z * z).mean())
        terms["loss"] = sum(self.weights[t] * terms[t] for t in TERMS) + self.prior * terms["prior"]
        if not grad:
            return terms, torch.zeros(0)
        data = torch.tensor(np.sum([r[1] for r in results], axis=0), dtype=F64)
        return terms, data + 2.0 * self.prior * z / len(z)

    def close(self) -> None:
        for p in self.pools:
            p.shutdown()


# --- Data -------------------------------------------------------------------


@dataclass
class Data:
    """Training and validation molecules of a stage."""

    dg: dict[str, list[Molecule]]
    force: dict[str, list[Molecule]]
    ion: dict[str, list[Molecule]]

    def training(self) -> list[Molecule]:
        return [m for part in (self.dg, self.force, self.ion) for m in part["train"]]


def two_conformers(obj: dict[str, Any]) -> list[int]:
    """The two conformers used of a molecule of the mean-force data."""
    n = len(obj["conformers"])
    return list(range(n)) if n <= 2 else sorted(random.Random(f"0:{obj['id']}").sample(range(n), 2))


def load(stage: Stage, charge_model: str) -> Data:
    """The molecules of a stage, without those that the charge model gives no charges."""

    def parts(dataset: str, ids: Sequence[str]) -> dict[str, list[Molecule]]:
        train, validation = holdout(ids, 0.1, "val:0")
        mols = {o["id"]: Molecule.from_json(o) for o in read_objects(dataset, ids)}
        return {p: [mols[i] for i in part if charge_model in mols[i].charges] for p, part in (("train", train), ("validation", validation))}

    wanted = {
        "train": set(rank(split("riniker", "train"), "0")[: stage.riniker]),
        "validation": set(rank(split("riniker", "validation"), "0")[: stage.riniker_validation]),
    }
    force: dict[str, list[Molecule]] = {"train": [], "validation": []}
    for obj in read_objects("riniker-train", wanted["train"] | wanted["validation"]):
        part = "train" if obj["id"] in wanted["train"] else "validation"
        molecule = Molecule.from_json(obj, two_conformers(obj))
        if charge_model in molecule.charges:
            force[part].append(molecule)
    ion_ids = [i for i in split("ions", "train") if i.split(":", 1)[0] in stage.ions]
    ion = parts("ions", ion_ids) if ion_ids else {"train": [], "validation": []}
    return Data(parts("freesolv", split("freesolv", "train")), force, ion)


def make_items(data: Data, space: Space, params: Parameters, weights: Mapping[str, float]) -> dict[str, list[Item]]:
    """The items of ``"train"`` and ``"validation"``, scaled by the variances of the training targets."""

    def item(m: Molecule, scale: dict[str, float], energy: float = 0.0) -> Item:
        rows = torch.tensor([space.row[params.entry(t)] for t in m.types])
        if m.force is None or "force" not in scale:
            return Item(rows, m.charge(params.charge_model), m.x[:1], scale, energy)
        projection = None
        if "torsion" in scale:
            bonds = rotatable_bonds(m.elements, m.bonds, m.x[0].numpy())
            projection = [torch.tensor(projections(x, bonds)[0]) for x in m.x.numpy()] if bonds else None
        return Item(rows, m.charge(params.charge_model), m.x, scale, 0.0, -m.force, projection)

    def weight(m: Molecule) -> float:
        s = m.targets.get("dg_exp_unc")
        return (sigma / s) ** 2 if s else 1.0

    dg = np.array([m.targets["dg_exp"] for m in data.dg["train"]])
    force = torch.cat([m.force.reshape(-1) for m in data.force["train"]])  # type: ignore[union-attr]
    var_dg, var_force = float(dg.var()), float(force.var(correction=0))
    if data.ion["train"]:
        sigma = float(np.median([s for m in data.ion["train"] if (s := m.targets.get("dg_exp_unc"))]))
        w, y = np.array([[weight(m), m.targets["dg_exp"]] for m in data.ion["train"]]).T
        var_ion = float((w * (y - (w * y).sum() / w.sum()) ** 2).sum() / w.sum())

    out: dict[str, list[Item]] = {}
    var_torsion = 0.0
    for part in ("train", "validation"):
        items = [item(m, {"dg": 1.0 / (len(data.dg[part]) * var_dg)}, m.targets["dg_exp"]) for m in data.dg[part]]  # type: ignore[arg-type]
        n = sum(m.x.numel() for m in data.force[part])
        scale = {"force": 1.0 / (n * var_force)} | ({"torsion": 1.0} if weights["torsion"] else {})
        forces = [item(m, dict(scale), 0.0) for m in data.force[part]]
        if weights["torsion"]:
            q = [
                torch.einsum("tni,ni->t", c, g)
                for i in forces
                if i.projection is not None and i.gradient is not None
                for c, g in zip(i.projection, i.gradient, strict=True)
            ]
            all_q = torch.cat(q)
            if part == "train":
                var_torsion = float(all_q.square().mean())
            for i in forces:
                i.scale["torsion"] = 1.0 / (len(all_q) * var_torsion)
        items += forces
        if data.ion[part]:
            total = sum(weight(m) for m in data.ion[part])
            items += [item(m, {"ion": weight(m) / (total * var_ion)}, m.targets["dg_exp"]) for m in data.ion[part]]  # type: ignore[arg-type]
        out[part] = items
    return out


# --- Optimisation -----------------------------------------------------------


def minimise(loss: Loss, stage: Stage, log: Callable[[dict[str, Any]], None]) -> tuple[torch.Tensor, dict[str, Any]]:
    """L-BFGS with a strong-Wolfe line search; returns the best ``z`` by validation score."""
    z = torch.zeros(len(loss.space.names), dtype=F64, requires_grad=True)
    optimiser = torch.optim.LBFGS(
        [z], max_iter=1, max_eval=20, history_size=20, line_search_fn="strong_wolfe",
        tolerance_grad=1e-10, tolerance_change=1e-12,
    )  # fmt: skip
    evaluations: list[dict[str, float]] = []

    def closure() -> torch.Tensor:
        terms, dz = loss("train", z.detach(), True)
        if not math.isfinite(terms["loss"]):
            raise FitError(f"The loss is not finite in stage {stage.name}.")
        evaluations.append(terms)
        z.grad = dz
        return torch.tensor(terms["loss"], dtype=F64)

    reference: dict[str, float] = {}
    best: dict[str, Any] = {"score": math.inf}
    best_z = z.detach().clone()
    worse, stop = 0, "iteration limit"
    for k in range(stage.max_iterations + 1):
        if k % stage.validate_every == 0 or k == stage.max_iterations or stop == "converged":
            terms, _ = loss("validation", z.detach(), False)
            reference = reference or {t: terms[t] for t, w in stage.score.items() if w}
            norm = sum(stage.score[t] for t in reference)
            score = sum(stage.score[t] * terms[t] / reference[t] for t in reference) / norm
            log({"iteration": k, "score": score, "validation": terms})
            worse += 1
            if score < best["score"]:
                best, best_z, worse = {"iteration": k, "score": score, "validation": terms}, z.detach().clone(), 0
            if worse >= stage.patience:
                stop = "no better validation score"
        if k == stage.max_iterations or stop != "iteration limit":
            break
        before, evaluations[:] = z.detach().clone(), []
        start = time.perf_counter()
        optimiser.step(closure)
        seconds = time.perf_counter() - start
        log({"iteration": k, "train": evaluations[0], "evaluations": len(evaluations), "seconds": seconds})
        if torch.equal(before, z.detach()):
            stop = "converged"
    return best_z, {**best, "stopped": stop, "iterations": k}


def run_stage(params: Parameters, stage: Stage, out: Path, workers: int) -> Parameters:
    """Fit one stage; writes ``<out>/<stage>.json``, ``.log.jsonl`` and ``.summary.json``."""
    params = params.copy()
    params.add_entries(stage.keys or [])
    for name, value in stage.start.items():
        params.data["globals"][GLOBAL_KEY[name]] = value
    data = load(stage, params.charge_model)
    used = {params.entry(t) for m in data.training() for t in m.types}
    space = Space(params, stage, used)
    weights = {"dg": 1.0, "force": 1.0, "torsion": stage.torsion, "ion": 1.0}
    items = make_items(data, space, params, weights)
    log_path = out / f"{stage.name}.log.jsonl"
    log_path.write_text("", encoding="utf-8")

    def log(entry: dict[str, Any]) -> None:
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")

    loss = Loss(space, items, weights, stage.prior, workers)
    try:
        z, summary = minimise(loss, stage, log)
    finally:
        loss.close()
    counts = {t: {p: len(m) for p, m in getattr(data, t).items()} for t in ("dg", "force", "ion")}
    names = [c if k is None else f"{c}[{k}]" for c, k in space.names]
    summary = {"stage": asdict(stage), "molecules": counts, **summary, "z": dict(zip(names, z.tolist(), strict=True))}
    (out / f"{stage.name}.summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    fitted = space.write(params, z)
    fitted.save(out / f"{stage.name}.json")
    return fitted


def run_recipe(recipe: Path, out: Path, workers: int) -> Parameters:
    """Run every stage of a recipe, each from the result of the one before. Every file written
    carries the recipe's name, description, provenance and any charge model, not those of the start."""
    spec = json.loads(recipe.read_text(encoding="utf-8"))
    params = Parameters.load(recipe.parent / spec["start"])
    parent = params.data["name"]
    params.data |= {k: spec[k] for k in ("name", "description", "charge_model") if k in spec}
    params.data["provenance"] = {"created": date.today().isoformat(), "parent": parent, **spec["provenance"]}
    out.mkdir(parents=True, exist_ok=True)
    for entry in spec["stages"]:
        params = run_stage(params, Stage(**entry), out, workers)
    return params
