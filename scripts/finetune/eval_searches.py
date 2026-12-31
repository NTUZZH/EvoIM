"""Measures of the searches with EvoIM-12B and the compared variants on the held-out settings.

    python scripts/finetune/eval_searches.py             writes results/finetune/eval_{runs,summary,paired}.csv

Base arm: runs/main/gemma and runs/study/gemma, seeds 1 to 3, cut after 100 calls; its 400-call cost is the reference.
``eval_paired.csv`` holds the change in cost after 100 calls with its test. The columns ``criterion_*`` state two limits that were set before
the searches: (a) at most half as many failed searches as the base model, (b) a median number of calls to the target of at most 0.7 times
that of the base model. ``stored`` returns the searches of the paper from eval_runs.csv and eval_progress.csv, without the run folders.
"""
import csv
import json
import sys
from math import inf, log
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parent))

from base_curves import calls_to, curve  # noqa: E402

from evoim.finetune.records import SOURCE_HASH, finished  # noqa: E402
from evoim.finetune.split import HELD_OUT  # noqa: E402
from evoim.loop import read_calls  # noqa: E402

ARMS = {"base": ("runs/main/gemma", "runs/study/gemma"), "variant_stored": ("runs/finetune/eval",), "variant_added": ("runs/finetune/eval",),
        "evoim12b": ("runs/finetune/eval",)}
ENGINE = {"base": "gemma-4-12b", "variant_stored": "variant_stored", "variant_added": "variant_added", "evoim12b": "evoim12b"}
SEEDS, BUDGET = (1, 2, 3), 100
MIN_BASE_FAILURES = 4


def collect(arm: str) -> dict:
    out = {}
    for s in HELD_OUT:
        for seed in SEEDS:
            for folder in ARMS[arm]:
                path = ROOT / folder / f"{s}__large__full__{ENGINE[arm]}__s{seed}"
                if finished(path):
                    header = json.loads((path / "run.json").read_text())
                    assert header["source_hash"] == SOURCE_HASH and header["config"]["requests_in_flight"] == 3
                    out[s, seed] = curve(read_calls(path))
    return out


def stored(arm: str) -> dict:
    """The searches of the paper in the form of ``collect``, from the result files."""
    out = {}
    with open(ROOT / "results/finetune/eval_runs.csv") as handle:
        for r in csv.DictReader(handle):
            if r["arm"] == arm:
                out[r["setting"], int(r["seed"])] = {"_by_call": [], "initial_cost": float(r["initial_cost"]), **{k: float(v) for k, v in r.items() if k.startswith("best_")},
                                                     **{k: v == "True" for k, v in r.items() if k.startswith("failed_")}}
    with open(ROOT / "results/finetune/eval_progress.csv") as handle:      # only the calls that lowered the cost, which is all that the measures use
        for r in csv.DictReader(handle):
            if r["arm"] == arm:
                out[r["setting"], int(r["seed"])]["_by_call"].append((int(r["call"]), float(r["cost"])))
    return out


def judge(base: dict, arm: dict) -> dict:
    """Failed searches and calls to the target over the searches (setting, seed) that both arms have finished."""
    keys = sorted(set(base) & set(arm))
    settings = {s for s, _ in keys}
    target = {s: 1.02 * median(base[k]["best_400"] for k in base if k[0] == s) for s in settings}
    base_failed, arm_failed = (sum(a[k][f"failed_{BUDGET}"] for k in keys) for a in (base, arm))
    base_calls = [calls_to(base[k]["_by_call"], target[k[0]], 401) for k in keys]
    arm_calls = [calls_to([c for c in arm[k]["_by_call"] if c[0] <= BUDGET], target[k[0]], inf) for k in keys]
    a = base_failed >= MIN_BASE_FAILURES and arm_failed <= base_failed / 2
    b = median(arm_calls) <= 0.7 * median(base_calls)
    return {"searches": len(keys), "settings": len(settings), "base_failed": base_failed, "failed": arm_failed,
            "base_median_calls": median(base_calls), "median_calls": median(arm_calls), "criterion_a": a, "criterion_b": b, "criterion": a or b}


def paired(base: dict, arm: dict) -> dict:
    """Cost after 100 calls by setting, and criterion (b) without the settings where it is trivial."""
    from scipy.stats import wilcoxon
    keys = sorted(set(base) & set(arm))
    settings = [s for s in HELD_OUT if any(k[0] == s for k in keys)]
    cost = lambda runs, s: median(runs[k][f"best_{BUDGET}"] for k in keys if k[0] == s)  # noqa: E731
    change = {s: cost(arm, s) / cost(base, s) - 1 for s in settings}
    p = float(wilcoxon([log(1 + c) for c in change.values()]).pvalue) if any(change.values()) else 1.0
    middle = median(change.values())
    # The target of (b) lies at or above the cost of the better tuned initial rule: every search reaches it at the first tie.
    trivial = [s for s in settings if 1.02 * median(base[k]["best_400"] for k in base if k[0] == s) >= median(base[k]["initial_cost"] for k in base if k[0] == s)]
    rest = judge({k: v for k, v in base.items() if k[0] not in trivial}, {k: v for k, v in arm.items() if k[0] not in trivial})
    lower = p < 0.05 and middle <= -0.02
    return {"searches": len(keys), "settings": len(settings), "median_change_percent": 100 * middle, "wilcoxon_p": p,
            "settings_lower": sum(c < 0 for c in change.values()), "settings_higher": sum(c > 0 for c in change.values()), "cost_criterion": lower,
            "trivial_settings": " ".join(trivial), "searches_without_trivial": rest["searches"], "base_median_calls_without_trivial": rest["base_median_calls"],
            "median_calls_without_trivial": rest["median_calls"], "criterion_b_without_trivial": rest["criterion_b"], "cost_or_criterion_b": lower or rest["criterion_b"],
            "_change": change}


def main():
    arms = {arm: collect(arm) for arm in ARMS}
    rows = [{"arm": arm, "setting": s, "seed": seed, **{k: v for k, v in c.items() if k != "_by_call"}} for arm, runs in arms.items() for (s, seed), c in runs.items()]
    with open(ROOT / "results/finetune/eval_runs.csv", "w", newline="") as handle:
        w = csv.DictWriter(handle, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    table, extra = [], []
    for arm in ARMS:
        if arm != "base" and arms[arm]:
            table.append({"arm": arm, "complete": len(arms[arm]) == len(arms["base"]) == len(HELD_OUT) * len(SEEDS), **judge(arms["base"], arms[arm])})
            print(table[-1])
            extra.append({"arm": arm, "complete": table[-1]["complete"], **paired(arms["base"], arms[arm])})
    if not table:
        return print(f"no finished evaluation search yet; base arm {len(arms['base'])} of {len(HELD_OUT) * len(SEEDS)}")
    with open(ROOT / "results/finetune/eval_summary.csv", "w", newline="") as handle:
        w = csv.DictWriter(handle, list(table[0]))
        w.writeheader()
        w.writerows(table)
    print("\nCost after 100 calls relative to base, median of the seeds, by setting")
    for row in extra:
        change = row.pop("_change")
        print(row)
        print("   change in %:", ", ".join(f"{s} {100 * c:+.1f}" for s, c in change.items()))
    with open(ROOT / "results/finetune/eval_paired.csv", "w", newline="") as handle:
        w = csv.DictWriter(handle, list(extra[0]))
        w.writeheader()
        w.writerows(extra)


if __name__ == "__main__":
    main()
