# alpbff-train

PyTorch implementation of the water model in `docs/MODEL.md`, with its fit and
validation. Set `ALPBFF_DATA` to the data directory first (`docs/DATA.md`).

```
uv run pytest
uv run python -m alpbff_train fit ../params/recipe.json --out ../runs/fit
uv run python -m alpbff_train validate alpb-ff=../params/alpb-ff.json --out ../runs/tests
uv run python -m alpbff_train golden
```

- `fit` runs the stages of a recipe one after another and writes the parameters, a
  log and a summary of each; the last stage's parameters (`ions-2.json`) are the result.
- `validate` evaluates parameter files on the test sets next to the baselines and
  writes `summary.md` and `summary.json` into a new directory.
- `golden` recomputes `fixtures/golden.json` with `params/alpb-ff.json` and
  `fixtures/golden-eeq-graph.json` with `params/alpb-ff-eeq-graph.json`. `kekule-alpb`
  copies both.
