"""Near-optimal policies of one turbine for the variants without an exact solution.

For the official accounting and the accounting per level, with and without campaign cost, the policies of several
grids are compared on the search stream, and the best one is simulated on the score stream. The estimates of the
optimal cost on all grids show how much they depend on the grid. The turbine of the official accounting without
campaign cost has an exact solution and serves as a check.

    python scripts/baselines/run_b9_policy.py --out results/baselines/b9_policies.csv
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from evoim.baselines.exact_farm import turbine_costs  # noqa: E402
from evoim.baselines.grid_farm import BeliefGrid, GridTurbine, simulate_lookahead  # noqa: E402
from evoim.envs.owf import HORIZON, WindFarmEnv, load_model  # noqa: E402
from evoim.evaluator import evaluate, standard_error  # noqa: E402
from evoim.settings import get_setting  # noqa: E402

VARIANTS = (("official", False), ("official", True), ("per_level", False), ("per_level", True))
GRIDS = ("100x100", "160x160", "200x200", "240x160", "240x240", "300x200")
COLUMNS = ("accounting", "campaign_cost", "grids", "estimates", "search_costs", "chosen_grid", "estimate", "cost", "se", "expert_cost", "expert_se",
           "inspections_level_0", "inspections_level_1", "repairs_level_0", "repairs_level_1", "episodes")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--grids", nargs="*", default=GRIDS, help="beliefs per age of level 0 and of level 1")
    parser.add_argument("--search-episodes", type=int, default=5_000)
    parser.add_argument("--episodes", type=int, default=10_000)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    model, rows = load_model(), []
    sizes = [tuple(map(int, g.split("x"))) for g in args.grids]
    grids = {(k, n[k]): BeliefGrid(model, k, n[k], HORIZON) for n in sizes for k in (0, 1)}
    for accounting, campaign in VARIANTS:
        costs, official = turbine_costs(1, campaign), accounting == "official"
        env = WindFarmEnv(1, campaign, accounting=accounting)
        estimates, found = [], []
        for n in sizes:
            problem = GridTurbine(costs, official, levels=(grids[0, n[0]], grids[1, n[1]]))
            estimates.append(problem.value)
            found.append(simulate_lookahead(problem, env, args.search_episodes, "search")[0].mean())
            problem = None                                        # frees the tables
            print(f"{accounting} campaign {campaign} grid {n} estimate {estimates[-1]:.3f} search {found[-1]:.3f}",
                  flush=True)
        best = int(np.argmin(found))
        problem = GridTurbine(costs, official, levels=(grids[0, sizes[best][0]], grids[1, sizes[best][1]]))
        cost, counts = simulate_lookahead(problem, env, args.episodes, "score")
        problem = None
        expert = evaluate(get_setting("owf_1" + "_cc" * campaign).heuristic, None, env, args.episodes, "score")
        row = dict(zip(COLUMNS, (accounting, int(campaign), " ".join(args.grids),
                                 " ".join(f"{v:.3f}" for v in estimates), " ".join(f"{v:.3f}" for v in found),
                                 args.grids[best], estimates[best], cost.mean(), standard_error(cost), expert.mean,
                                 expert.se, *counts[0], *counts[1], args.episodes)))
        rows.append({k: f"{v:.6g}" if isinstance(v, float) else v for k, v in row.items()})
        print(rows[-1], flush=True)
        with open(args.out, "w", newline="") as f:
            table = csv.DictWriter(f, COLUMNS)
            table.writeheader()
            table.writerows(rows)


if __name__ == "__main__":
    main()
