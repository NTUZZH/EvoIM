"""Genetic programming on the population of training systems; the same command continues a stopped run.

    python scripts/population/run_gp_full.py --seed 1 --structures 300 --workers 2
"""
import argparse
import json
import logging
import sys
from pathlib import Path

from setup import RUNS, options, population_constants

from evoim.baselines.gp import GPConfig
from evoim.baselines.runs import BaselineRun
from evoim.population.gp_full import FullGP

p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
p.add_argument("--seed", type=int, required=True)
p.add_argument("--structures", type=int, default=300)
p.add_argument("--workers", type=int, default=1)
p.add_argument("--profile", default="population")
p.add_argument("--starts", type=int, default=2)
p.add_argument("--evaluations", type=int, default=450)
p.add_argument("--runs", default=str(RUNS))
a = p.parse_args()
folder = Path(a.runs) / f"population_cost__{a.profile}__gpfull__none__s{a.seed}"
if BaselineRun.finished(folder) is None:
    folder.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    config = GPConfig("population_cost", a.seed, a.structures, options("cost", starts=a.starts, evaluations=a.evaluations), a.profile,
                      max_depth=8, workers=a.workers)
    summary = FullGP(config, folder, {k: v["constants"] for k, v in population_constants().items()}).run()
    print(json.dumps({k: v for k, v in summary.items() if k != "front"}, indent=1))
sys.exit(0)
