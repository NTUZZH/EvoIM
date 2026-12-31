r"""Tables of the study without a language model: loss, optimism and the number of repetitions that a study needs.

Loss: true cost of the rule selected in the learned models minus the mean true cost of the rules selected in the true
simulator (``--reference`` runs), in percent of the latter. ``fitted beliefs`` means that the rule runs in the true
system with the beliefs of the learned model, ``true beliefs`` with those of the benchmark.
Optimism: true cost with fitted beliefs minus the mean cost over the learned models, in percent of the reference.
Every value is a mean over the data seeds with its standard error; the seeds are the only repetitions. This error leaves
out the one of the reference, which is common to all losses of a setting and stands in the column ``reference_se``.

    python scripts/dwm/summarize.py results/dwm/fixed_rules_S.jsonl --reference results/dwm/fixed_reference.jsonl \
        --out results/dwm/fixed_rules_S_summary.csv
"""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import t as student


def load(path):
    return [json.loads(line) for line in path.open()]


def se(x):
    return float(np.std(x, ddof=1) / math.sqrt(len(x))) if len(x) > 1 else float("nan")


def repetitions(sd, half_width):
    """Smallest number of data seeds whose 95% interval of a mean has at most this half-width."""
    if not math.isfinite(sd):
        return None
    for n in range(2, 1000):
        if student.ppf(0.975, n - 1) * sd / math.sqrt(n) <= half_width:
            return n
    return 1000


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("results", type=Path)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--half-width", type=float, nargs="+", default=[2.0, 4.0], help="percent of the reference cost")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    reference = defaultdict(lambda: defaultdict(list))
    for row in load(args.reference):
        for r in row["results"]:
            reference[row["setting"]][r["kind"]].append(r["true_cost"])
    for setting, kinds in reference.items():
        x = kinds["rule"]
        print(f"{setting}: selected in the true simulator {np.mean(x):.2f} (SE {se(x):.2f}, SD {np.std(x, ddof=1):.2f}, "
              f"{len(x)} tuner seeds); expert heuristic tuned there {np.mean(kinds['expert']):.2f}, published constants "
              f"{np.mean(kinds['published expert']):.2f}")

    cells = defaultdict(list)
    for row in load(args.results):
        base = np.mean(reference[row["setting"]]["rule"])
        for r in row["results"]:
            cells[row["setting"], row["policy"], row["histories"], r["arm"], r["kind"]].append({
                "seed": row["seed"], "fitted": 100 * (r["deployed_cost"] / base - 1), "true": 100 * (r["true_cost"] / base - 1),
                "optimism": 100 * (r["deployed_cost"] - r["model_mean"]) / base,
                "above_score": r["deployed_cost"] > r["model_score"], "cost": r["deployed_cost"]})
    rows = []
    for (setting, policy, size, arm, kind), values in sorted(cells.items(), key=lambda x: (x[0][4] != "rule", *x[0][:4])):
        column = {k: np.array([v[k] for v in values], float) for k in values[0]}
        rows.append({"setting": setting, "policy": policy, "histories": size, "arm": arm, "kind": kind,
                     "seeds": len(values), "cost_fitted_beliefs": column["cost"].mean(),
                     **{f"{name}{suffix}": f(column[k]) for name, k in (
                         ("loss_fitted_beliefs", "fitted"), ("loss_true_beliefs", "true"), ("optimism", "optimism"))
                        for suffix, f in (("", np.mean), ("_se", se))},
                     "sd_between_seeds": float(np.std(column["fitted"], ddof=1)) if len(values) > 1 else float("nan"),
                     "share_above_score": column["above_score"].mean(),
                     "reference_se": 100 * se(reference[setting]["rule"]) / np.mean(reference[setting]["rule"])})
    print("\nLoss and optimism in percent of the reference cost, mean (SE) over data seeds")
    for r in rows:
        print(f"{r['setting']:12s} {r['policy']:8s} N={r['histories']:<6d} {r['kind']:6s} {r['arm']:8s} n={r['seeds']}  "
              f"loss, fitted beliefs {r['loss_fitted_beliefs']:7.1f} ({r['loss_fitted_beliefs_se']:4.1f})  "
              f"true beliefs {r['loss_true_beliefs']:6.1f} ({r['loss_true_beliefs_se']:4.1f})  "
              f"optimism {r['optimism']:6.1f} ({r['optimism_se']:4.1f})  above its score {100 * r['share_above_score']:3.0f}%")

    print("\nLoss with fitted beliefs minus that of the arm kappa = 1 on the same data set, percentage points")
    for setting, policy in dict.fromkeys((k[0], k[1]) for k in cells):
        for low, high in ((0, 300), (300, math.inf)):
            for arm in dict.fromkeys(k[3] for k in cells):
                by_seed = defaultdict(list)           # the sizes of one data seed are nested, so a seed is one unit
                for (s, p, size, a, kind), values in cells.items():
                    if (s, p, a, kind) == (setting, policy, arm, "rule") and arm != "1" and low <= size < high:
                        other = {v["seed"]: v["fitted"] for v in cells.get((s, p, size, "1", kind), [])}
                        for v in values:
                            if v["seed"] in other:
                                by_seed[v["seed"]].append(v["fitted"] - other[v["seed"]])
                if by_seed:
                    means = [np.mean(v) for v in by_seed.values()]
                    print(f"{setting:12s} {policy:8s} {'N < 300 ' if low == 0 else 'N >= 300'} {arm:8s} {np.mean(means):6.2f} "
                          f"(SE {se(means):.2f}, {len(means)} data seeds, {sum(map(len, by_seed.values()))} data sets)")

    print("\nData seeds needed for a 95% interval of the mean loss with the given half-width (percentage points)")
    for setting, size in dict.fromkeys((r["setting"], r["histories"]) for r in rows):
        sds = [r["sd_between_seeds"] for r in rows if (r["setting"], r["histories"], r["kind"]) == (setting, size, "rule")]
        sd = math.sqrt(np.mean(np.square(sds)))
        print(f"{setting:12s} N={size:<6d} SD between data seeds {sd:5.2f}  " + "  ".join(
            f"+-{h:g}: {repetitions(sd, h)}" for h in args.half_width))
    if args.out:
        with args.out.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, rows[0])
            writer.writeheader()
            writer.writerows([{k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in rows])


if __name__ == "__main__":
    main()
