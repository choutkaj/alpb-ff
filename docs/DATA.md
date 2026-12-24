# Data

All data live under `$ALPBFF_DATA` (or `--data DIR`), a git-ignored directory. Nothing in it is
committed. Downloaded files are untrusted: no script from them is run, Python that reads them runs
with `-I`, and archives are unpacked with `tarfile`'s `data` filter or a path check.

## Sources

| Source | Version | License | Use |
|---|---|---|---|
| Riniker: Katzberger and Riniker, Chem. Sci. (2024), doi:10.1039/D4SC02432J; data doi:10.3929/ethz-b-000667722 | 2024 | CC BY-SA 4.0 | mean solvent forces: fit, validation, tests |
| FreeSolv: Mobley and Guthrie, J. Comput. Aided Mol. Des. 28, 711 (2014); Duarte Ramos Matos et al., J. Chem. Eng. Data 62, 1559 (2017); doi:10.5281/zenodo.1161245 | v0.52 | CC BY 4.0 | hydration free energies: fit, validation, test |
| FlexiSol: Wittmann, Selzer, Grimme, Chem. Sci. 16, 22976 (2025) | `7b44798` | MIT | hydration free energies of drug-like molecules: test only |
| SolProp (CombiSolv-Exp): Vermeire, Chung, Green, J. Am. Chem. Soc. 144, 10785 (2022); Vermeire, Green, Chem. Eng. J. 418, 129307 (2021); doi:10.5281/zenodo.5970538 | v1.2 | CC BY 4.0 | hydration free energies outside FreeSolv: test only |
| IonSolv-Aq: Zheng and Green, J. Phys. Chem. A 127, 10268 (2023); doi:10.5281/zenodo.10081239 | v1.0 | CC BY 4.0 | ions: fit, validation, test |
| DISSOLVE: Nevolianis et al., Fluid Phase Equilib. (2023), doi:10.1016/j.fluid.2023.113801; data doi:10.22000/883 | v1 | CC BY 4.0 | ions: fit, validation, test |
| DISSOLVE2-ANIONS (D2A): Nevolianis, Zheng et al., J. Am. Chem. Soc. 147, 30626 (2025); doi:10.5281/zenodo.15604045 | v2a | CC BY 4.0 | anions, computed values: fit, validation, test |

A parameter set fitted to the Riniker forces is licensed CC BY-SA 4.0 with a `.license` file that
names the data. `sources.lock.json` in the data directory records URL, size and hashes of every file.

## Reproducing the prepared data

```
python -I tools/data/fetch.py                               # all sources but Riniker's forces
python -I tools/data/fetch.py riniker2024 --include-large   # 4.6 GB more
uv run --no-project --python 3.12 --with rdkit python -I tools/data/solprop.py --data DIR
cd prepare && cargo run --release -- DATASET                # each dataset below
```

| Dataset | Molecules | Conformers | Left out |
|---|---|---|---|
| `riniker-train` | 19,997 of a random 20,000 | 170,282 | 3 with a valence that the Ash network rejects |
| `riniker-test` | 1,000 | 8,958 | |
| `freesolv` | 642 | 642 | |
| `flexisol` | 290 of 297 | 6,613 | 7 siloxanes |
| `solprop` | 1,066 | 1,066 | inputs dropped by `solprop.py`: 70 FlexiSol solutes, 10 without carbon, 8 above 30 heavy atoms, 1 isotope label, 1 without geometry |
| `ions` | 3,812 of 4,156 (3,656 anions, 156 cations) | 3,812 | 178 duplicates, 166 others |

Each run writes `prepared/<dataset>.jsonl.gz` and a report that counts every skipped molecule by
reason. Molecules are read with kekule, keep every hydrogen explicit, get MDL aromaticity and NAGL Ash
charges (`openff-gnn-am1bcc-1.0.0`), and are checked: finite values, unique bonds, charges that sum to
the formal charge. All sets but Riniker's also pass through kekule's Rosemary force field, which leaves out
molecules it has no parameters for and gives library charges to 3 ions.

`prepare/Cargo.toml` pins a published kekule revision. The fit used data prepared with an earlier,
unpublished one. All six datasets were regenerated with the pinned revision and compared: the
molecules, geometries, forces and target values are equal, and so are the charges, except for five small
molecules whose charges differ by at most 4.5e-8 e.

## Splits

Committed lists of molecule ids, without data:

| File | Parts |
|---|---|
| `freesolv.json` | 514 train, 128 test; 51 of the training molecules are held out for validation |
| `riniker.json` | 17,997 train, 2,000 validation, both from `riniker-train`; the publisher's 1,000 test molecules are `riniker-test` |
| `ions.json` | 3,048 train, 764 test, stratified by source and charge; 305 of the training ions are held out for validation. 31 of the 703 D2A test ions have a stereoisomer in training |
| `flexisol.json` | 270 solutes, all test; the other 20 are also in the training part of `freesolv.json` |
| `solprop.json` | 530 solutes with an experimental value whose InChIKey connectivity block is not in FreeSolv, all test |

Fits use the first 5,000 Riniker training molecules in the order of `sha256("0:<id>")`. Ranks 6,001 to
7,000 are the second blind set, used once for the sets of Amendment 4. Ranks 5,001 to
6,000 are the first blind set of `docs/PROTOCOL.md`; without stereochemistry, 6 of them are the same as a
training and 4 the same as a validation molecule.

## What the targets are

### Mean solvent forces (Riniker)

The publishers froze a solute snapshot in TIP3P water, averaged the force on every solute atom over
200 ps, and subtracted the vacuum force of the same force field (OpenFF 2.0.0). The mean force is
`-dW/dx`. Things to know:

- The simulations used AM1-BCC charges of the OpenFF toolkit; this project uses Ash, a network trained
  on AM1-BCC charges. Over the test molecules they differ by 0.031 e (root mean square; measured once, the code is not
  kept), most on amide
  and lactam atoms and on nitrogen in fused aromatic rings. A model with Ash charges cannot reproduce
  that part of the reference.
- The forces are averages of a finite simulation. `docs/REPORT.md` estimates the noise in the
  torsional component.
- Explicit solvent used PME with a 1.0 nm cutoff and the vacuum reference no cutoff, which adds a
  small systematic difference for solutes larger than 1 nm.

### Hydration free energies (FreeSolv, SolProp, FlexiSol)

1 mol/L in both phases, 298 K, converted with 1 kcal = 4.184 kJ.

- **FreeSolv** has one 3D structure per molecule. 37 of its SDF files draw nitro groups with two
  single-bonded O-; the preparation corrects them.
- **SolProp** values are averages of its literature sources per solute. It gives no structures: the
  geometry is the lowest of ten RDKit ETKDGv3 conformers after MMFF94s minimization in vacuum.
- **FlexiSol** gives conformer ensembles in gas and solution with r2SCAN-3c energies. Its protocol is
  followed: the Boltzmann average of `E_el + W` over the solution conformers minus that of `E_el` over
  the gas conformers. Bonds come from the reference SMILES, mapped onto every conformer by graph
  isomorphism.

### Ions

Every value comes from a thermodynamic cycle: gas-phase acidity, aqueous pKa, solvation free energy of
the neutral partner, and the solvation free energy `P` of the proton.

| | IonSolv-Aq | DISSOLVE | D2A |
|---|---|---|---|
| Aqueous ions | 118 anions, 155 cations | 56 anions, 51 cations | 3,776 anions |
| Gas-phase acidity | experimental | experimental | **computed** (DLPNO-CCSD(T)) |
| Solvation of the neutral | experimental | experimental | **predicted**; the source does not name the method |
| Uncertainty used, kcal/mol | 2.4 to 4.0, from the source | 1.5, from the paper | 3.0, assumed |
| Used | 266 | 31 | 3,515 |

D2A therefore holds computed values in all but the pKa. The report gives its errors apart from those on
experimental ions.

**Proton scale.** The sources used different values of `P`. Each record gives its own:

```
anion:  P = RT ln10 pKa - dG_gas - RT ln 24.46 + dG(neutral) - dG(ion)
cation: P = dG(ion) - dG(neutral) - dG_gas - RT ln 24.46 + RT ln10 pKa
```

The mean of a source is -265.898 (IonSolv-Aq), -262.746 (DISSOLVE) and -254.299 kcal/mol (D2A), with
standard deviations of at most 0.061. All values are converted to -265.9 kcal/mol by
`dG - z (P - P_ref)`. Another choice of `P_ref` would shift all anions one way and all cations the other,
which no data here can decide.

**Duplicates.** A graph that several sources hold is taken from the first of IonSolv-Aq, DISSOLVE and
D2A. Within a source nothing is removed: 79 graphs occur more than once in D2A, as stereoisomers with
different values, such as maleate and fumarate. 30 of these groups have members in both training and test. Between sources, values differ by 1.5 to 2.3 kcal/mol
(standard deviation) and by up to 9 kcal/mol, about the accuracy of ion data. D2A is also shifted: after
the conversion to one proton scale its values are on average 1.6 kcal/mol (6.7 kJ/mol) more negative than
those of IonSolv-Aq over 95 shared graphs. Ion stage 2 of the fit rests on D2A and inherits this.

**Geometries** come from the sources, one per ion. Where a geometry does not match the SMILES (58 ions,
mostly protons that moved), the ion is left out.

## Prepared records

Gzipped JSON lines. The first line is a header (`"format": "alpb-ff/prepared"`, version 2, dataset,
units, charge model, source, limit). Every other line is a molecule:

| Field | Content |
|---|---|
| `id`, `dataset`, `smiles`, `name`, `notes` | identity and per-molecule remarks |
| `elements`, `formal_charges` | per atom |
| `bonds` | `[i, j, order, aromatic]`, `i < j` from 0; order 1 to 3, or 4 for any other |
| `charges_ash`, `charges_ash_source` | Ash charges, e, from the network, its lookup table or a library |
| `charges_gasteiger`, `charges_eeq_graph` | optional: charges of kekule's Gasteiger and EEQ-graph models, e, or null where the model refuses the molecule |
| `conformers` | `coords` (nm), `target.mean_force` (kJ/mol/nm) or null, `source`: where it comes from and, for FlexiSol, the phase and `el_r2scan_3c` |
| `targets` | `dg_exp` and its uncertainty `dg_exp_unc`, kJ/mol, or null |

The two optional fields are needed only for the recipes that name those charge models. `prepare/` does not
write them yet: EEQ-graph is not in the kekule revision it is built against. They were added to the prepared records by
a separate tool built against a newer one, so the EEQ-graph and Gasteiger fits cannot be
reproduced from this repository alone until `prepare/` is updated. Gasteiger charges are null for 2 of
19,997 training molecules, one of them in the validation part.
