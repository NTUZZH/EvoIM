"""Anytime curves of the base model from the logs of its finished searches: results/finetune/base_curves.csv.

    python scripts/finetune/base_curves.py

Costs are search costs (stage 3, score stream). ``rule_*`` is the best rule written by the model, ``best_*`` also
counts the tuned initial rules. Calls are counted in the order of their index. ``failed_*`` means: the reported
rule (lowest complexity within 1% of the best cost) is less than 2% below the better tuned initial rule, on search
costs. ``fresh_failed_400`` is the published flag of results/main/summary.csv on fresh episodes, where it exists.
"""
import csv
import json
import sys
from pathlib import Path
from statistics import median
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from evoim.archive import reported_rule  # noqa: E402
from evoim.finetune.records import LOCAL_ENGINE, finished  # noqa: E402
from evoim.finetune.split import TRAIN, family, part  # noqa: E402
from evoim.loop import read_calls  # noqa: E402

POINTS = (10, 30, 100, 400)
FOLDERS = ("runs/main/gemma", "runs/study/gemma", "runs/population/one")


def curve(records: list) -> dict:
    ok = [r for r in records if r["valid"] and r["stage3_cost"] is not None]
    initial = min(r["stage3_cost"] for r in ok if r["iteration"] == 0)
    calls = [r for r in records if r["iteration"]]
    out = {"calls": len(calls), "initial_cost": initial}
    for k in POINTS:
        rules = [r["stage3_cost"] for r in ok if 0 < r["iteration"] <= k]
        shown = [SimpleNamespace(cost=r["stage3_cost"], complexity=r["complexity"], order=r["iteration"])
                 for r in ok if r["iteration"] <= k and not r["duplicate_of"]]
        out[f"rule_{k}"] = min(rules, default="")
        out[f"best_{k}"] = min([initial] + rules)
        out[f"gain_{k}_percent"] = 100 * (1 - out[f"best_{k}"] / initial)
        out[f"failed_{k}"] = reported_rule(shown).cost > 0.98 * initial
        out[f"valid_{k}"] = sum(r["valid"] for r in calls if r["iteration"] <= k) / min(k, len(calls))
    first = min((r for r in calls if r["valid"]), key=lambda r: r["iteration"])
    out["first_valid_call"], out["first_valid_cost"] = first["iteration"], first["stage3_cost"] if first["stage3_cost"] is not None else "rejected"
    by_call = sorted((r["iteration"], r["stage3_cost"]) for r in ok if r["iteration"])
    out["_by_call"] = by_call
    out["cpu_seconds_per_call"] = sum(r["cpu_seconds"] for r in calls) / len(calls)
    return out


def calls_to(by_call: list, target: float, censored: int) -> int:
    return next((i for i, c in by_call if c <= target), censored)


def main():
    fresh = {(r["setting"], r["seed"], r["source"]): r["failed"] for r in csv.DictReader(open(ROOT / "results/main/summary.csv"))}
    rows = []
    for folder in FOLDERS:
        for path in sorted((ROOT / folder).iterdir()):
            if not path.is_dir() or not finished(path):
                continue
            header = json.loads((path / "run.json").read_text())
            assert header["engine"]["name"] == LOCAL_ENGINE
            s, seed = header["setting"], header["search_seed"]
            rows.append({"setting": s, "part": part(s), "family": family(s), "seed": seed, "folder": folder, **curve(read_calls(path)),
                         "fresh_failed_400": fresh.get((s, str(seed), "study" if "study" in folder else "main"), "")})
    for s in {r["setting"] for r in rows}:
        mine = [r for r in rows if r["setting"] == s]
        target = 1.02 * median(r["best_400"] for r in mine)
        for r in mine:
            r["calls_to_102_of_median_400"] = calls_to(r["_by_call"], target, 401)
            r["calls_to_102_of_own_400"] = calls_to(r["_by_call"], 1.02 * r["best_400"], 401)
    order = {s: i for i, s in enumerate(TRAIN)}
    rows.sort(key=lambda r: (r["part"] != "train", order.get(r["setting"], 99), r["setting"], r["seed"]))
    for r in rows:
        del r["_by_call"]
    path = ROOT / "results/finetune/base_curves.csv"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"{'setting':30}{'runs':>5} {'median gain % after 10/30/100/400':>36} {'failed 100/400':>15} {'valid 100':>10} {'calls to 102% of median 400 (sorted)':>40}")
    for s in dict.fromkeys(r["setting"] for r in rows):
        m = [r for r in rows if r["setting"] == s]
        gains = " ".join(f"{median(r[f'gain_{k}_percent'] for r in m):7.1f}" for k in POINTS)
        print(f"{s:30}{len(m):5} {gains:>36} {sum(r['failed_100'] for r in m):>9}/{sum(r['failed_400'] for r in m):<5} "
              f"{median(r['valid_100'] for r in m):10.2f}   {sorted(r['calls_to_102_of_median_400'] for r in m)}")
    for name in ("train", "held-out"):
        for only in (True, False):
            m = [r for r in rows if r["part"] == name and (r["seed"] <= 3 or not only)]
            print(name, "seeds 1-3" if only else "all seeds", len(m), "runs; failed after 10/30/100/400:", [sum(r[f"failed_{k}"] for r in m) for k in POINTS],
                  "median calls to target:", median(r["calls_to_102_of_median_400"] for r in m))


if __name__ == "__main__":
    main()
