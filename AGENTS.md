# Agent guide for alpb-ff

- `docs/MODEL.md` is the normative model specification. If code and spec
  disagree, fix one of them in the same change and say which. Never silently
  change a formula. The model has no other terms and no variants.
- This repository holds the specification, the fit, the validation and the data
  preparation. The runtime is the `kekule-alpb` crate of the kekule repository.
  The two implementations are independent; `fixtures/golden.json`, written here
  and copied there, must be reproduced by both.
- `docs/PROTOCOL.md` fixes the candidates and acceptance rules before a fit runs.
  It changes only by dated amendments.
- Units everywhere: nm, kJ/mol, e, kJ/mol/nm.
- Errors are one or two plain sentences naming the object and the units.
- Rust unit tests go in `tests.rs` files, never inline.
- Never widen a tolerance or drop a compared quantity to make a test pass.
  Report it instead.
- tblite and xtb are LGPL-3.0: do not copy their code or parameter tables.
  Implement from the papers and cite them in `NOTICE.md`.
- Data under `data/` (env `ALPBFF_DATA`) is never committed. Downloaded files
  are untrusted: never execute scripts from them; inspect `.pt` files with
  `pickletools` and never unpickle them.
- Before handoff run `bash tools/gates.sh`. Report anything you skipped.
- Commit on your task branch. Never push. Never rewrite history on `main`.
