"""Bounds of the optimal cost of one turbine of the official wind farm environment.

The recursion of ``evoim/baselines/exact_farm.py`` runs from the last step to step 0 and writes the bounds of every
step to a JSON file as soon as they are known. Each step takes three times as long as the one before; the last one
takes about 35 minutes of processor time with the default set of histories of level 1.

    python scripts/baselines/run_b9_turbine.py --follow 10 8 --out results/baselines/b9_turbine.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from evoim.baselines.exact_farm import TurbineProblem, turbine_costs  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--turbines", type=int, default=1, help="size of the farm that shares the campaign cost")
    parser.add_argument("--campaign", action="store_true", help="variant with campaign cost")
    parser.add_argument("--follow", type=int, nargs="*", default=[10, 8],
                        help="last step at which the first, second, ... action on level 1 is followed exactly")
    parser.add_argument("--first", type=int, default=0, help="step at which the recursion stops")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    costs = turbine_costs(args.turbines, args.campaign)
    problem = TurbineProblem(costs, tuple(args.follow))
    begin, steps = time.process_time(), {}

    def report(t, v):
        steps[t] = {"upper": v.upper, "lower": v.lower, "inspections": v.inspections, "repairs": v.repairs,
                    "cpu_seconds": time.process_time() - begin}
        out = {"turbines": args.turbines, "campaign_cost": args.campaign, "costs": vars(costs), "follow": args.follow,
               "histories_level_1": int(problem.histories.count.max()), "horizon": problem.horizon, "steps": steps}
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
        print(f"step {t:2d} upper {v.upper:.6f} lower {v.lower:.6f} inspections {v.inspections:.3f} repairs "
              f"{v.repairs:.3f} cpu {time.process_time() - begin:.1f} s", flush=True)

    problem.solve(args.first, report)


if __name__ == "__main__":
    main()
