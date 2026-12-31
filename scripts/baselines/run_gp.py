"""Genetic programming with the budget of the main search. A stopped run continues with the same command.

    python scripts/baselines/run_gp.py --setting struct_uc_10 --seed 1
    python scripts/baselines/run_gp.py --setting owf_1_cc --seed 1 --profile ablation

The number of structures is the number of engine calls of the profile. No engine is needed.
"""
import argparse
import sys

from common import add_arguments, search_config, show, start_logging

from evoim.baselines.gp import GPConfig, GPSearch
from evoim.baselines.runs import BaselineRun


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    add_arguments(parser)
    for name in ("population", "elites", "tournament"):
        parser.add_argument(f"--{name}", type=int)
    args = parser.parse_args(argv)
    base = search_config(args)
    changes = {k: getattr(args, k) for k in ("population", "elites", "tournament") if getattr(args, k) is not None}
    config = GPConfig(args.setting, args.seed, base.calls, base.evaluation, base.profile, workers=base.workers, **changes)
    folder = args.runs / f"{args.setting}__{base.profile}__gp__none__s{args.seed}"
    summary = BaselineRun.finished(folder)
    if summary is None:
        start_logging(folder)
        summary = GPSearch(config, folder).run()
    show(summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
