"""Choice of the estimator of variant S by the likelihood of held-out histories.

For every setting, logging policy, number of histories and data seed, the estimators are fitted to the training
histories. The score is the log-likelihood of 2,000 other histories of the same logging policy, per system history,
minus that of the true model. No rule is simulated here.

    python scripts/dwm/estimator_study.py --out results/dwm/estimators.csv
"""
import argparse
import csv
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from evoim.dwm.hidden import (PLAIN, POLICIES, bootstrap_weights, choose_smoothing, count, fit_states,  # noqa: E402
                              generate, log_likelihood, true_model)

SIZES = (30, 100, 300, 1000, 3000, 10000)
HELD_OUT = 2000


def estimators(data, seed):
    """Name and strengths of the estimators; those with chosen strengths use the training data only."""
    free = choose_smoothing(data, seed, monotone=(False,))
    ordered = choose_smoothing(data, seed, monotone=(True,))
    return {"plain": PLAIN, "smooth": free, "smooth, ordered": ordered,
            "smooth, chosen": choose_smoothing(data, seed), "smooth, one matrix": replace(free, ages=np.inf)}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--settings", nargs="+", default=["owf_1", "struct_uc_5", "struct_uc_10"])
    parser.add_argument("--policies", nargs="+", default=list(POLICIES))
    parser.add_argument("--sizes", nargs="+", type=int, default=list(SIZES))
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for setting in args.settings:
        truth, _ = true_model(setting)
        for policy in args.policies:
            held_out = count(generate(setting, policy, HELD_OUT, 0, "held_out"))
            best = log_likelihood(truth, held_out)
            for seed in range(1, args.seeds + 1):
                data = generate(setting, policy, max(args.sizes), seed)
                for size in args.sizes:
                    part = data.first(size)
                    counts, resampled = count(part), count(part, bootstrap_weights(size, 0, seed))
                    for name, s in estimators(part, seed).items():
                        for sample, c in (("all", counts), ("bootstrap", resampled)):
                            value = log_likelihood(fit_states(c, s), held_out)
                            rows.append({"setting": setting, "policy": policy, "histories": size, "seed": seed,
                                         "estimator": name, "sample": sample,
                                         **{k: (value[k] - best[k]) / HELD_OUT for k in value}, "strengths": s})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, rows[0])
        writer.writeheader()
        writer.writerows(rows)
    names = list(dict.fromkeys(r["estimator"] for r in rows))
    for setting in args.settings:
        print(f"{setting}: log-likelihood of the transitions per history minus the true model, mean over logging policies "
              f"and seeds")
        for size in args.sizes:
            cell = {n: np.mean([r["moves"] for r in rows if (r["setting"], r["histories"], r["estimator"], r["sample"])
                                == (setting, size, n, "all")]) for n in names}
            other = {f"{k} {n}": np.mean([r[k] for r in rows if (r["setting"], r["histories"], r["estimator"], r["sample"])
                                          == (setting, size, n, "all")])
                     for k in ("initial", "repaired", "outcomes") for n in ("plain", "smooth, chosen")}
            print(f"  N = {size:6d}  " + "  ".join(f"{n} {v:8.4f}" for n, v in cell.items())
                  + "   | " + ", ".join(f"{k} {v:.4f}" for k, v in other.items()))


if __name__ == "__main__":
    main()
