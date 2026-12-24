# alpb-ff

An implicit water model for fixed-charge force fields: the free energy `W(x)` of
moving a molecule at fixed coordinates from vacuum into water, and its gradient.
It is the ALPB form used by xTB (generalized Born with a shape correction and a
surface term), with parameters per atom type fitted for the partial charges of
OpenFF's NAGL model "Ash" (`openff-gnn-am1bcc-1.0.0`).

This repository holds the specification, the fit, the validation and the data
preparation. To use the model, take the Rust crate `kekule-alpb` of
[kekule](https://github.com/choutkaj/kekule), which evaluates it as a potential for
minimization and dynamics.

| Path | Content |
|---|---|
| `docs/MODEL.md` | the normative model: equations, atom types, parameter files |
| `docs/PROTOCOL.md` | candidates and acceptance rules, with dated amendments |
| `docs/REPORT.md` | the fit, accuracy next to baselines, limitations |
| `docs/DATA.md` | sources, licenses, preparation, splits |
| `params/alpb-ff-eeq-graph.json` | a less accurate set for kekule's EEQ-graph charges |
| `params/alpb-ff.json` | the fitted parameters for Ash charges; `alpb-ff-initial.json` are the literature values the fit starts from, `recipe.json` its settings |
| `fixtures/` | reference values that both implementations must reproduce, for each parameter set |
| `python/` | the PyTorch implementation, the fit and the validation |
| `prepare/`, `tools/data/` | downloading and preparing the data |

The set passes the acceptance rules set for it. OBC2/ACE is the usual implicit water of
molecular dynamics, with the same charges and nothing fitted:

| | alpb-ff | OBC2/ACE |
|---|---|---|
| Torsional forces, external test set (1,000 molecules), relative error | 0.72 | 0.84 |
| Torsional forces, blind set (973 molecules), relative error | 0.65 | 0.70 |
| Atomic forces, external test set, relative error | 0.32 | 0.56 |
| Hydration free energy, FreeSolv test (128), mean absolute error | 3.8 kJ/mol | 6.6 kJ/mol |
| Hydration free energy, SolProp outside FreeSolv (530) | 6.9 kJ/mol | 9.2 kJ/mol |
| Hydration free energy, FlexiSol (270) | 10.1 kJ/mol | 13.1 kJ/mol |
| Solvation free energy of ions, experimental (61) | 10.5 kJ/mol | 26.8 kJ/mol |

Free energies of large lipophilic molecules are too positive, by 13 kJ/mol on average above
20 heavy atoms in SolProp. Conformer populations and proteins have not been tested.
`docs/REPORT.md` gives intervals and all limitations.

A second set, `params/alpb-ff-eeq-graph.json`, belongs to the EEQ-graph charges of kekule. It is
less accurate (torsional forces 0.83, atomic forces 0.52, FreeSolv 5.2 kJ/mol), and poor for
ions and for molecules with four or more fluorine atoms. Use it only where Ash charges are not an
option. A set for Gasteiger charges failed the acceptance rules.

## Reproducing the parameters

Download and prepare the data (`docs/DATA.md`), then:

```
cd python
export ALPBFF_DATA=...
uv run python -m alpbff_train fit ../params/recipe.json --out ../runs/fit
uv run python -m alpbff_train validate alpb-ff=../runs/fit/ions-2.json --out ../runs/fit-tests
```

`bash tools/gates.sh` runs all checks.

## License

The code is licensed under MIT or Apache-2.0, at your option. `params/alpb-ff.json`
and `params/alpb-ff-eeq-graph.json` are licensed under CC BY-SA 4.0, because they are fitted to
data under that license; keep the `.license` file of each with it. `NOTICE.md` lists sources.
