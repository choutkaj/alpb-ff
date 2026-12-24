# Notices and provenance

alpb-ff implements published models from their papers. No code or parameter
table is copied from xtb or tblite, which are LGPL-3.0.

## Model

- ALPB: G. Sigalov, A. Fenley, A. Onufriev, J. Chem. Phys. 124, 124902 (2006).
- The combination of ALPB with the P16 kernel and the smooth surface for water:
  S. Ehlert, M. Stahn, S. Spicher, S. Grimme, J. Chem. Theory Comput. 17, 4250
  (2021).
- P16 kernel: A. W. Lange, J. M. Herbert, J. Chem. Theory Comput. 8, 1999 (2012).
- Born radii: A. Onufriev, D. Bashford, D. A. Case, Proteins 55, 383 (2004); pair
  integral: G. D. Hawkins, C. J. Cramer, D. G. Truhlar, J. Phys. Chem. 100, 19824
  (1996).
- `spec/lebedev/194.txt`: V. I. Lebedev, D. N. Laikov, Dokl. Math. 59, 477 (1999),
  generated with SciPy's `scipy.integrate.lebedev_rule` (BSD-3-Clause).

## Baseline OBC2/ACE (`python/src/alpbff_train/baselines.py`)

- Still kernel: W. C. Still, A. Tempczyk, R. C. Hawley, T. Hendrickson, J. Am.
  Chem. Soc. 112, 6127 (1990).
- Radii (mbondi2), screening factors and the surface term are the published values
  as listed in OpenMM's `customgbforces.py` (MIT).
- `python/tests/gbsa_obc_fixture.json` holds reference values of OpenMM's
  GBSAOBCForce model, computed with a separate port of its reference code (MIT).

## Data and parameters

Datasets are downloaded into a git-ignored directory; `docs/DATA.md` lists them
with their citations and licenses. The repository contains molecule ids
(`splits/`) and, in `fixtures/golden.json`, the SMILES and one geometry of 44
molecules from FreeSolv, IonSolv-Aq, DISSOLVE and DISSOLVE2-ANIONS (CC BY 4.0) and
FlexiSol (MIT, copyright 2025 L. Wittmann, C. E. Selzer, S. Grimme), converted to
nm, with charges, energies and gradients computed here. `fixtures/golden-eeq-graph.json`
holds only computed values for the same molecules.

- `params/alpb-ff-initial.json` holds literature values only and is licensed like
  the code.
- `params/alpb-ff.json` and `params/alpb-ff-eeq-graph.json` are fitted to CC BY-SA 4.0 data
  and licensed CC BY-SA 4.0; the `.license` file of each names every data source.
