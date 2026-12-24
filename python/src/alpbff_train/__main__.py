"""Command line: ``python -m alpbff_train fit | validate | golden``. The first two need
``ALPBFF_DATA`` (docs/DATA.md)."""

from __future__ import annotations

import argparse
from pathlib import Path

from alpbff_train import REPO_ROOT


def main() -> None:
    parser = argparse.ArgumentParser(prog="alpbff_train", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    f = commands.add_parser("fit", help="run a fit recipe")
    f.add_argument("recipe", type=Path, nargs="?", default=REPO_ROOT / "params" / "recipe.json")
    v = commands.add_parser("validate", help="evaluate parameter files next to the baselines")
    v.add_argument("sets", nargs="+", metavar="NAME=FILE", help="FILE can be obc2:CHARGE_MODEL")
    v.add_argument("--reference", default="obc2", help="model that differences are taken from")
    v.add_argument("--blind", type=int, choices=(1, 2), help="a blind set instead of the other tests")
    commands.add_parser("golden", help="recompute fixtures/golden.json and golden-eeq-graph.json with their parameter sets")
    for p in (f, v):
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.command == "fit":
        from alpbff_train.fit import run_recipe

        run_recipe(args.recipe, args.out, args.workers)
    elif args.command == "golden":
        from alpbff_train.golden import write

        write()
    else:
        from alpbff_train.validation import run

        sets = dict(s.split("=", 1) for s in args.sets)
        print(run(sets, args.out, reference=args.reference, workers=args.workers, blind=args.blind))


if __name__ == "__main__":
    main()
