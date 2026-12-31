"""What a log without damage states determines: variant O against variant S and the true model.

1. Log-likelihood of the observable part (actions, outcomes, failures) of 2,000 held-out histories, per system history,
   minus that of the true model: for hidden Markov models with 4, 6, 9 and 13 states, for the number of states chosen
   inside the training data, and for the model of variant S fitted to the same histories with logged states.
2. Two fits with different numbers of states: largest difference in quantities that the records determine (failure
   belief without action, after inspections without detection, and after a detection) and in quantities that they do not
   determine (``cond_mean`` after 10 steps without action).

Every data set is one row; rows that are in the file already are not computed again.

    python scripts/dwm/outcome_study.py --out results/dwm/outcomes.csv
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from evoim.dwm.hidden import POLICIES, choose_smoothing, count, fit_states, generate, true_model  # noqa: E402
from evoim.dwm.outcomes import (STATES, choose_states, fit_chain, record_likelihood, records, sequences,  # noqa: E402
                                to_model)

HELD_OUT = 2000
HISTORIES = {"no action": {}, "no detection every third step": {t: 0 for t in range(2, 40, 3)},
             "detection at step 5": {5: 1}}


def beliefs(model, outcomes, horizon):
    """Failure belief of component type 0 before the evidence of each step, and the mean damage index at step 10."""
    b, course, damage = model.initial[0], [], None
    index = np.arange(b.size) / (b.size - 1)
    for t in range(horizon):
        b = b @ model.transition[0, t]
        course.append(b[-1])
        if t in outcomes:
            d = model.detection[0]
            b = b * (d if outcomes[t] else 1 - d)
            b = b / b.sum()
        if t == 9:
            damage = float(b @ index)
    return np.array(course), damage


def compare(setting, policy, size, seed, truth, held_out, best):
    """One row of the output: all models fitted to one data set."""
    part, begin = generate(setting, policy, size, seed), time.process_time()
    logs = records(part)
    kinds, ages = range(int(logs.kinds.max()) + 1), part.horizon + 1
    chosen, _ = choose_states(logs, seed)
    models = {K: to_model([fit_chain(sequences(logs, k), K, seed) for k in kinds], ages, [True] * len(kinds)) for K in STATES}
    row = {"setting": setting, "policy": policy, "histories": size, "seed": seed, "chosen_states": chosen,
           "cpu_seconds": round(time.process_time() - begin, 2)}
    models["S"] = fit_states(count(part), choose_smoothing(part, seed))
    for name, m in models.items():
        row[f"loglik_{name}"] = (record_likelihood(m, held_out) - best) / HELD_OUT
    row["loglik_chosen"] = row[f"loglik_{chosen}"]
    for label, outcomes in HISTORIES.items():
        a, b, c = (beliefs(m, outcomes, part.horizon) for m in (models[6], models[13], truth))
        row[f"belief gap 6 to 13 states, {label}"] = float(np.abs(a[0] - b[0]).max())
        row[f"belief gap to truth, {label}"] = float(np.abs(b[0] - c[0]).max())
        row[f"largest true belief, {label}"] = float(c[0].max())
    row["damage index 6 states"], row["damage index 13 states"], row["damage index truth"] = (
        beliefs(m, {}, part.horizon)[1] for m in (models[6], models[13], truth))
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--settings", nargs="+", default=["owf_1", "struct_uc_5"])
    parser.add_argument("--policies", nargs="+", default=list(POLICIES))
    parser.add_argument("--sizes", nargs="+", type=int, default=[30, 100, 300, 1000])
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    if args.out.exists():
        with args.out.open() as handle:
            rows = [{k: v if k in ("setting", "policy") else float(v) if k not in ("histories", "seed") else int(v)
                     for k, v in r.items()} for r in csv.DictReader(handle)]
    done = {(r["setting"], r["policy"], r["histories"], r["seed"]) for r in rows}
    truth = {s: true_model(s)[0] for s in args.settings}
    held_out = {(s, p): records(generate(s, p, HELD_OUT, 0, "held_out")) for s in args.settings for p in args.policies}
    best = {k: record_likelihood(truth[k[0]], v) for k, v in held_out.items()}
    with args.out.open("a", newline="") as handle:
        for seed in range(1, args.seeds + 1):
            for size in args.sizes:
                for key in held_out:
                    if (*key, size, seed) in done:
                        continue
                    row = compare(*key, size, seed, truth[key[0]], held_out[key], best[key])
                    row = {k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()}
                    writer = csv.DictWriter(handle, row)
                    if not rows:
                        writer.writeheader()
                    writer.writerow(row)
                    handle.flush()
                    rows.append(row)
                    print(*key, size, seed, f"{row['cpu_seconds']} s, {row['chosen_states']} states chosen", flush=True)
    shown = [k for k in rows[0] if k not in ("setting", "policy", "histories", "seed")]
    for setting in args.settings:
        for size in args.sizes:
            part = [r for r in rows if (r["setting"], r["histories"]) == (setting, size)]
            print(f"{setting} N={size}: " + "; ".join(f"{k} {np.mean([r[k] for r in part]):.4g}" for k in shown), flush=True)


if __name__ == "__main__":
    main()
