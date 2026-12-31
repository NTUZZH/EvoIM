"""Rules reported after 100 calls, base model against EvoIM-12B, on the test episodes: results/finetune/final_at_100.csv and _summary.json.

    python scripts/finetune/final_at_budget.py

Reads the rules of ``rules_at_budget.py`` and the records that ``scripts/final_eval.py --rules`` wrote for them. It simulates nothing
and refuses to run while a record is missing. The statistics come from ``paired`` of ``eval_searches.py``, with the test cost
of the reported rule in the place of the search cost ``best_100``. For comparison the same function is applied to the search
cost of the reported rule and to ``best_100`` itself, the lowest search cost, as in results/finetune/eval_paired.csv.
The table has one row per held-out setting: medians of the seeds for both arms, their relative change, and the cost and standard error of
every search. The summary beside it (``<name of --out>_summary.json``) holds the statistics over the settings and by type of system for the
three costs; changes of at most EQUAL percent count as equal. ``paper_numbers.py`` reads both files.
``--rehearsal`` accepts records of the score stream and a part of the rules; it needs its own ``--records`` and ``--out``.
"""
import argparse
import csv
import json
import sys
from math import log
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parent))

from eval_searches import BUDGET, SEEDS, paired, stored  # noqa: E402

from evoim.final import RULE, Records, Target  # noqa: E402
from evoim.finetune.split import HELD_OUT  # noqa: E402

RULES, RECORDS, OUT = ROOT / "results/finetune/rules_at_100.jsonl", ROOT / "results/final", ROOT / "results/finetune/final_at_100.csv"
ARMS = {"base": "base", "evoim12b": "evoim12b"}          # arm -> name in eval_searches.py
EPISODES = 10_000
EQUAL = 0.05                                             # percent, as EQUAL in paper/figures/src/make_settings_macros.py
TYPES = {"struct": "structures", "owf": "farms", "Cologne": "roads"}      # first letters of a setting -> type of system


def stop(text: str):
    raise SystemExit(f"STOP: {text}")


def match(rules: list[dict], records: Records, rehearsal: bool) -> list[dict]:
    """The record of every rule; ends when one is missing or does not fit."""
    known, found, missing = {(r["setting"], r["key"]): r for r in records.rows if r["kind"] == RULE}, [], []
    for rule in rules:
        record = known.get((rule["setting"], Target(rule["setting"], RULE, rule["program"]).key))
        if record is None or not any(s.get("label") == rule["label"] and s.get("run_folder") == rule["run_folder"] for s in record["sources"]):
            missing.append(rule["label"])
            continue
        if not rehearsal and (record["stream"], record["first"], record["episodes"]) != ("test", 0, EPISODES):
            stop(f"{rule['label']}: {record['episodes']} episodes from {record['first']} of the {record['stream']} stream")
        if record["agrees"] is False:
            print(f"warning: {rule['label']}: the two backends disagree (record {record['key']})")
        found.append(record)
    if missing:
        stop(f"{len(missing)} of {len(rules)} rules have no record in {records.folder}: " + "; ".join(missing[:5]) + (" ..." if len(missing) > 5 else ""))
    for setting in {r["setting"] for r in rules}:
        used = {(r["backend"], r["stream"], r["first"], r["episodes"]) for r in found if r["setting"] == setting}
        if len(used) > 1:
            stop(f"{setting}: the records use different episodes or backends: {used}")
    return found


def with_cost(runs: dict, cost: dict) -> dict:
    """The runs of an arm as ``paired`` expects them, with ``cost`` as the cost after 100 calls."""
    return {k: {**runs[k], f"best_{BUDGET}": c} for k, c in cost.items()}


def type_of(setting: str) -> str:
    return next(name for start, name in TYPES.items() if setting.startswith(start))


def statistics(change: dict) -> dict:
    """Statistics over settings of the changes in percent {setting: change}, one value per setting; the test is two-sided."""
    from scipy.stats import wilcoxon
    v = list(change.values())
    top = max(change, key=change.get)
    return {"settings": len(v), "median_change_percent": median(v), "lowest_change_percent": min(v), "highest_change_percent": max(v), "highest_setting": top,
            "lower": sum(x < -EQUAL for x in v), "equal": sum(abs(x) <= EQUAL for x in v), "higher": sum(x > EQUAL for x in v),
            "wilcoxon_p": float(wilcoxon([log(1 + x / 100) for x in v]).pvalue) if any(v) else 1.0}


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--rules", type=Path, default=RULES)
    p.add_argument("--records", type=Path, default=RECORDS)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--rehearsal", action="store_true")
    args = p.parse_args()
    if args.rehearsal and (args.records.resolve() == RECORDS.resolve() or args.out.resolve() == OUT.resolve()):
        p.error("a rehearsal needs its own --records and --out")
    rules = [json.loads(line) for line in args.rules.read_text().splitlines()]
    present = {(r["arm"], r["setting"], r["seed"]) for r in rules}
    if len(present) != len(rules) or not args.rehearsal and present != {(a, s, k) for a in ARMS for s in HELD_OUT for k in SEEDS}:
        stop(f"{args.rules} does not hold one rule for each of the 120 searches")
    found = match(rules, Records(args.records), args.rehearsal)

    runs = {arm: stored(name) for arm, name in ARMS.items()}
    test = {arm: {} for arm in ARMS}
    search = {arm: {} for arm in ARMS}
    se, backend = {}, {}
    for rule, record in zip(rules, found):
        key = rule["setting"], rule["seed"]
        test[rule["arm"]][key], search[rule["arm"]][key] = record["mean"], rule["search_cost"]
        se[rule["arm"], *key], backend[rule["setting"]] = record["se"], record["backend"]
    if set(test["base"]) != set(test["evoim12b"]):
        stop("the two arms do not hold the same searches")

    costs = {"test": test, "search": search, "search_best": {a: {k: runs[a][k][f"best_{BUDGET}"] for k in test[a]} for a in ARMS}}
    rows = []
    for setting in [s for s in HELD_OUT if s in backend]:
        seeds = sorted(k for s, k in test["base"] if s == setting)
        row = {"setting": setting, "type": type_of(setting), "backend": backend[setting]}
        for name, cost in costs.items():
            row.update({f"{name}_median_{arm}": median(cost[arm][setting, k] for k in seeds) for arm in ARMS})
            row[f"{name}_change_percent"] = 100 * (row[f"{name}_median_evoim12b"] / row[f"{name}_median_base"] - 1)
        for arm in ARMS:                                 # standard error of the simulated mean of the rule at the median
            row[f"test_median_se_{arm}"] = next((se[arm, setting, k] for k in seeds if test[arm][setting, k] == row[f"test_median_{arm}"]), "")
        for arm in ARMS:
            for k in SEEDS:
                row.update({f"test_cost_{arm}_s{k}": test[arm].get((setting, k), ""), f"test_se_{arm}_s{k}": se.get((arm, setting, k), "")})
        rows.append(row)

    measures = {"test cost of the reported rule": {a: with_cost(runs[a], test[a]) for a in ARMS},
                "search cost of the reported rule": {a: with_cost(runs[a], search[a]) for a in ARMS},
                f"lowest search cost (best_{BUDGET})": {a: {k: runs[a][k] for k in test[a]} for a in ARMS}}
    print(f"EvoIM-12B relative to the base model after {BUDGET} calls, median of the seeds by setting" + (" (REHEARSAL)" if args.rehearsal else ""))
    changes, summary = {}, {"budget": BUDGET, "rehearsal": args.rehearsal, "stream": found[0]["stream"], "episodes": found[0]["episodes"], "equal_percent": EQUAL,
                            "measures": {}}
    for (name, arms), key in zip(measures.items(), costs):
        result = paired(arms["base"], arms["evoim12b"])
        changes[name] = result["_change"]
        change = {r["setting"]: r[f"{key}_change_percent"] for r in rows}
        s = statistics(change)
        if (s["settings"], abs(s["median_change_percent"] - result["median_change_percent"]) < 1e-9, abs(s["wilcoxon_p"] - result["wilcoxon_p"]) < 1e-9) != (result["settings"], True, True):
            stop(f"{name}: the table and paired() of eval_searches.py differ")
        types = {t: {k: c for k, c in change.items() if type_of(k) == t} for t in TYPES.values()}
        summary["measures"][key] = {"searches_per_arm": result["searches"], **s, "types": {t: statistics(part) for t, part in types.items() if part}}
        print(f"  {name:34s} searches per arm {result['searches']}, settings {s['settings']}, median change {s['median_change_percent']:+.3f}%, "
              f"lower {s['lower']}, higher {s['higher']}, equal {s['equal']}, Wilcoxon p = {s['wilcoxon_p']:.4g}")
    print(f"\n{'change in %':42s}{'test':>9}{'search':>9}{'lowest':>9}")
    for setting in next(iter(changes.values())):
        print(f"{setting:42s}" + "".join(f"{100 * c[setting]:+9.2f}" for c in changes.values()))
    with open(args.out, "w", newline="") as handle:
        w = csv.DictWriter(handle, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    second = args.out.with_name(args.out.stem + "_summary.json")
    second.write_text(json.dumps(summary, indent=1) + "\n")
    print(f"wrote {args.out} and {second}")


if __name__ == "__main__":
    main()
