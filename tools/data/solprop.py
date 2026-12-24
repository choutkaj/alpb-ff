"""Neutral solutes with experimental hydration free energies (SolProp v1.2, CombiSolv-Exp), with one geometry each.

Reads ``raw/solprop/repo/SolProp_v1.2/Data/CombiSolv-Exp.xlsx`` under the data directory (CC BY 4.0,
298 K, 1 mol/L in both phases) and writes, for ``alpbff-prepare solprop``::

    <data>/solprop/solutes.csv           id,smiles,dg_exp,dg_exp_unc   (kJ/mol)
    <data>/solprop/geometries/<id>.xyz   angstrom
    <data>/solprop/report.json           counts and skips

The id is the connectivity block of the InChIKey, so stereoisomers and mobile-hydrogen tautomers are
one solute; repeated values are averaged. Left out: solutes of the FlexiSol reference lists (their
own test set), and solutes that are charged, radicals, several components, isotope labelled, without
carbon, with more than 30 heavy atoms or with elements outside H C N O F P S Cl Br I. The geometry is
the lowest of ten ETKDGv3 conformers after MMFF94s minimization in vacuum. ``splits/solprop.json``
names the solutes that are not in FreeSolv either; only those are a test set.

    uv run --no-project --python 3.12 --with rdkit python -I tools/data/solprop.py --data DIR
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import multiprocessing
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

from rdkit import Chem, RDLogger, rdBase
from rdkit.Chem import AllChem, rdForceFieldHelpers

KJ_PER_KCAL = 4.184
SOURCE = "raw/solprop/repo/SolProp_v1.2/Data/CombiSolv-Exp.xlsx"
FLEXISOL = "raw/flexisol/repo/data/references"
ELEMENTS = {"H", "C", "N", "O", "F", "P", "S", "Cl", "Br", "I"}
MAX_HEAVY = 30
CONFORMERS = 10
XLSX = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"


def solute_key(mol: Chem.Mol) -> str:
    """Connectivity block of the InChIKey."""
    return Chem.MolToInchiKey(mol).split("-")[0]


def first_sheet(path: Path) -> list[dict[str, str]]:
    """Rows of the first sheet of an .xlsx file as ``{header: text}``."""
    with zipfile.ZipFile(path) as z:
        strings = [
            "".join(t.text or "" for t in si.iter(f"{XLSX}t"))
            for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall(f"{XLSX}si")
        ]
        rows = []
        for row in ET.fromstring(z.read("xl/worksheets/sheet1.xml")).iter(f"{XLSX}row"):
            cells = {}
            for c in row.findall(f"{XLSX}c"):
                v = c.find(f"{XLSX}v")
                if v is not None and v.text is not None:
                    text = strings[int(v.text)] if c.get("t") == "s" else v.text
                    cells[re.match("[A-Z]+", c.get("r")).group()] = text
            rows.append(cells)
    header = rows[0]
    return [{header[k]: v for k, v in r.items() if k in header} for r in rows[1:]]


def flexisol_keys(root: Path) -> set[str]:
    """Keys of every FlexiSol solute, whatever its solvent or property."""
    keys = set()
    for name in ("dgsolv-references.csv", "logkab-references.csv"):
        with open(root / FLEXISOL / name, encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                mol = Chem.MolFromSmiles(row["SMILES"].strip())
                if mol is None:
                    raise SystemExit(f"FlexiSol SMILES not read, so it cannot be excluded: {row['SMILES']}")
                keys.add(solute_key(mol))
    return keys


def unusable(mol: Chem.Mol | None) -> str | None:
    """Why a solute cannot be used, or ``None``."""
    if mol is None:
        return "SMILES not read"
    if len(Chem.GetMolFrags(mol)) != 1:
        return "several components"
    if Chem.GetFormalCharge(mol) != 0:
        return "charged"
    if any(a.GetNumRadicalElectrons() for a in mol.GetAtoms()):
        return "radical"
    if any(a.GetIsotope() for a in mol.GetAtoms()):
        return "isotope label"
    if not {a.GetSymbol() for a in mol.GetAtoms()} <= ELEMENTS:
        return "element without parameters"
    if not any(a.GetSymbol() == "C" for a in mol.GetAtoms()):
        return "no carbon"
    if mol.GetNumHeavyAtoms() > MAX_HEAVY:
        return f"more than {MAX_HEAVY} heavy atoms"
    return None


def embed(job: tuple[str, str]) -> tuple[str, str | None]:
    """``(key, XYZ text or None)``: the lowest-energy MMFF94s conformer in vacuum."""
    key, smiles = job
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    parameters = AllChem.ETKDGv3()
    parameters.randomSeed = 0
    ids = list(AllChem.EmbedMultipleConfs(mol, CONFORMERS, parameters))
    if not ids:
        parameters.useRandomCoords = True
        ids = list(AllChem.EmbedMultipleConfs(mol, CONFORMERS, parameters))
    mmff = rdForceFieldHelpers.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94s")
    if not ids or mmff is None:
        return key, None
    mmff.SetMMFFDielectricModel(1)  # constant dielectric
    mmff.SetMMFFDielectricConstant(1.0)
    best = None
    for i in ids:
        field = rdForceFieldHelpers.MMFFGetMoleculeForceField(mol, mmff, confId=i)
        field.Initialize()
        for _ in range(10):
            if field.Minimize(maxIts=500) == 0:
                break
        energy = field.CalcEnergy()
        if best is None or energy < best[0]:
            best = (energy, i)
    return key, Chem.MolToXYZBlock(mol, confId=best[1])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    RDLogger.DisableLog("rdApp.*")
    water = solute_key(Chem.MolFromSmiles("O"))
    flexisol = flexisol_keys(args.data)
    skipped: collections.Counter = collections.Counter()
    solutes: dict[str, dict] = {}
    rows = 0
    for row in first_sheet(args.data / SOURCE):
        solvent = Chem.MolFromSmiles(row.get("smiles_solvent") or "")
        if solvent is None or solvent.GetNumAtoms() == 0 or solute_key(solvent) != water:
            continue
        rows += 1
        mol = Chem.MolFromSmiles(row["smiles_solute"])
        reason = unusable(mol)
        key = solute_key(mol) if reason is None else None
        if key in flexisol:
            reason = "FlexiSol solute"
        if reason is not None:
            skipped[reason] += 1
            continue
        entry = solutes.setdefault(key, {"smiles": Chem.MolToSmiles(mol), "dg": [], "unc": []})
        entry["dg"].append(float(row["dGsolv_avg [kcal/mol]"]) * KJ_PER_KCAL)
        if row.get("dGsolv_std [kcal/mol]"):
            entry["unc"].append(float(row["dGsolv_std [kcal/mol]"]) * KJ_PER_KCAL)

    out = args.data / "solprop"
    (out / "geometries").mkdir(parents=True, exist_ok=True)
    failed = []
    with multiprocessing.Pool(args.workers) as pool:
        for key, xyz in pool.imap_unordered(embed, [(k, e["smiles"]) for k, e in sorted(solutes.items())], chunksize=8):
            if xyz is None:
                failed.append(key)
            else:
                (out / "geometries" / f"{key}.xyz").write_text(xyz, encoding="utf-8", newline="\n")
    with open(out / "solutes.csv", "w", encoding="utf-8", newline="\n") as handle:
        handle.write("id,smiles,dg_exp,dg_exp_unc\n")
        for key, e in sorted(solutes.items()):
            if key not in failed:
                unc = repr(sum(e["unc"]) / len(e["unc"])) if e["unc"] else ""
                handle.write(f"{key},{e['smiles']},{sum(e['dg']) / len(e['dg'])!r},{unc}\n")
    report = {
        "source": SOURCE,
        "rdkit": rdBase.rdkitVersion,
        "water_rows": rows,
        "solutes": len(solutes) - len(failed),
        "skipped_rows": dict(skipped.most_common()),
        "no_geometry": sorted(failed),
    }
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
