# Changelog

All notable changes to alpb-ff. Nothing has been released yet; versions follow
semantic versioning once one is. The model is specified in `docs/MODEL.md`;
results are in `docs/REPORT.md`.

## Unreleased (0.1.0)

### A set for EEQ-graph charges (2026-12-24)
- `params/alpb-ff-eeq-graph.json` is a water set for kekule's EEQ-graph charges. It passes the
  rules of Amendment 4, but is less accurate than the Ash set on every test.
- A set for Gasteiger charges was fitted under the same rules, failed on torsional forces and is
  not included.
- The trainer takes the charges of the charge model that a parameter set names.

### Water only, atom types (2026-12-23)
- The model is again parameterized per atom type, for water and NAGL Ash charges
  only. The 25-solvent and Gasteiger sets, the Rust core, the GPU backend and the
  kekule adapter are removed. The
  runtime is the `kekule-alpb` crate.
- `docs/PROTOCOL.md` fixes candidates, baselines and acceptance rules. New tests:
  torsional mean forces and SolProp solutes outside FreeSolv, next to OBC2/ACE and
  atom-count baselines.
- The fit has a loss term for torsional mean forces.
- Parameter files are version 5: every type entry is complete, and the grid is fixed.
- The charge-dependent surface term stays, with either sign: validation is worse without it
  or with favourable values only. It is now called the charge-surface term.
- The set beats OBC2/ACE on torsional forces, on a blind and on an external test set.
- The data tool builds against a published kekule revision, so others can prepare the data.

Earlier states, never released or published: 25 solvents with parameters per element,
and ablations of the model.
