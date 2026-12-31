"""Rules that the searches with the base model and with EvoIM-12B report after 100 calls: results/finetune/rules_at_100.jsonl.

    python scripts/finetune/rules_at_budget.py

Reads run logs only and simulates nothing. A search is cut to the initial rules and the calls 1 to 100 in a temporary
copy of its log, and ``select_from_run`` of ``evoim/final.py`` chooses the reported rule from this copy. The output is the input
of ``scripts/final_eval.py --rules``. ``run`` and ``folder`` name the search as in the records of ``--runs``, so the
protection against a second rule of one search also covers these rules. The file is written after all checks have passed.
"""
import argparse
import csv
import json
import subprocess
import sys
import tempfile
from collections import Counter
from math import isclose
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parent))

from eval_searches import ARMS, BUDGET, ENGINE, SEEDS  # noqa: E402

from evoim.archive import reported_rule  # noqa: E402
from evoim.checks import SELECTION_MARGIN  # noqa: E402
from evoim.final import RULE, Records, Target, folder_name, select_from_run  # noqa: E402
from evoim.finetune.records import finished  # noqa: E402
from evoim.finetune.split import HELD_OUT  # noqa: E402
from evoim.loop import read_calls  # noqa: E402

OUT = ROOT / "results/finetune/rules_at_100.jsonl"
CAMPAIGN = ROOT / "results/final"                       # records of scripts/final_eval.py
NAMES = {"base": "base", "evoim12b": "evoim12b"}        # arm -> name in eval_searches.py
TOLERANCE = 1e-9


def check(condition, text: str) -> None:
    if not condition:
        raise SystemExit(f"CHECK FAILED: {text}")


def run_folder(arm: str, setting: str, seed: int) -> Path:
    name = NAMES[arm]
    found = [p for f in ARMS[name] if finished(p := ROOT / f / f"{setting}__large__full__{ENGINE[name]}__s{seed}")]
    check(len(found) == 1, f"{arm} {setting} seed {seed}: {len(found)} finished runs")
    return found[0]


def select_at(folder: Path, calls: int) -> dict:
    """``select_from_run`` on the run as it stood after ``calls`` calls.

    The summary of the cut run must name its reported rule. The name comes from ``reported_rule`` of ``evoim/archive.py``, with
    which the search itself writes its summary, so ``select_from_run`` compares the two selections as it does for a full run.
    """
    records = [r for r in read_calls(folder) if r["iteration"] <= calls]
    check({r["iteration"] for r in records} == set(range(calls + 1)), f"{folder.name}: calls 1 to {calls} are not complete")
    ids = {r["program_id"] for r in records}
    check(all(r["duplicate_of"] in ids for r in records if r["duplicate_of"]), f"{folder.name}: a duplicate refers to a later call")
    reported = reported_rule([SimpleNamespace(id=r["program_id"], cost=r["stage3_cost"], complexity=r["complexity"], order=k)
                              for k, r in enumerate(records) if r["valid"] and r["stage3_cost"] is not None and not r["duplicate_of"]])
    with tempfile.TemporaryDirectory() as temporary:
        view = Path(temporary) / folder.parent.name / folder.name
        view.mkdir(parents=True)
        (view / "run.json").write_text((folder / "run.json").read_text())
        (view / "summary.json").write_text(json.dumps({"status": "finished", "calls": calls, "reported": {"id": reported.id}}))
        (view / "calls.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
        found = select_from_run(view)
    check(found["source"]["folder"] == folder_name(folder), f"{folder.name}: folder name")
    return found


def planned_keys(folders: list[Path]) -> list[str]:
    """Rule hashes that ``final_eval.py --runs ... --dry-run`` prints, in the order of ``folders``."""
    done = subprocess.run([sys.executable, str(ROOT / "scripts/final_eval.py"), "--baselines", "--dry-run", "--runs", *map(str, folders)],
                          capture_output=True, text=True, check=True)
    rows = [line.split() for line in done.stdout.splitlines()]
    check(not any(r and r[0] == "skipped:" for r in rows), "the dry run skipped a run")
    return [r[2] for r in rows if len(r) > 2 and r[1] == RULE]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    table = {(r["arm"], r["setting"], int(r["seed"])): r for r in csv.DictReader(open(ROOT / "results/finetune/eval_runs.csv"))}
    campaign = Records(CAMPAIGN)
    rows, folders, full, late = [], [], [], []
    for arm in NAMES:
        for setting in HELD_OUT:
            for seed in SEEDS:
                folder = run_folder(arm, setting, seed)
                found = select_at(folder, BUDGET)
                check(found["setting"] == setting and found["source"]["search_seed"] == seed, f"{folder.name}: header")
                source = found["source"]
                rows.append({"setting": setting, "program": found["program"], "label": f"{arm} {setting} seed {seed}, {BUDGET} calls",
                             "arm": arm, "seed": seed, "calls": BUDGET, "search_cost": found["search_cost"], "search_se": found["search_se"],
                             "best_search_cost": found["best_search_cost"], "run_folder": str(folder.relative_to(ROOT)),
                             "run": source["run"], "folder": source["folder"], "program_id": source["program_id"]})
                folders.append(folder)
                full.append(select_from_run(folder))
                order = [r["iteration"] for r in read_calls(folder)]
                position = {i: k for k, i in enumerate(order)}
                first_after = min((k for k, i in enumerate(order) if i > BUDGET), default=len(order))
                late.append(([i for i in range(1, BUDGET + 1) if position[i] > first_after], source["program_id"]))

    # 1. numbers of rules
    check(len(rows) == 120 and set(Counter(r["arm"] for r in rows).values()) == {60}, "120 rules, 60 per arm")
    check(set(Counter((r["arm"], r["setting"]) for r in rows).values()) == {3}, "three rules per setting and arm")
    keys = [Target(r["setting"], RULE, r["program"], [r]).key for r in rows]
    print(f"1. {len(rows)} rules, 60 per arm, 3 per setting and arm; {len(set(keys))} different (setting, rule) pairs")
    for key, count in Counter(keys).items():
        if count > 1:
            print("   same rule:", "; ".join(f"{r['label']} ({r['program_id']})" for r, k in zip(rows, keys) if k == key))

    # 2. EvoIM-12B: the cut changes nothing, since its searches have 100 calls
    mine = [i for i, r in enumerate(rows) if r["arm"] == "evoim12b"]
    planned = planned_keys([folders[i] for i in mine])
    check(planned == [keys[i] for i in mine], "the dry run of final_eval.py plans other rules for EvoIM-12B")
    check(all(full[i]["program"] == rows[i]["program"] for i in mine), "EvoIM-12B: other program text than in the full run")
    print(f"2. EvoIM-12B: {len(planned)} rule hashes of final_eval.py --runs --dry-run and the program texts are identical")

    # 3. search costs against eval_runs.csv
    exceptions = Counter()
    for r in rows:
        old = table[NAMES[r["arm"]], r["setting"], r["seed"]]
        rule_100, best_100 = float(old["rule_100"] or "inf"), float(old["best_100"])
        check(isclose(r["best_search_cost"], best_100, rel_tol=TOLERANCE), f"{r['label']}: best cost {r['best_search_cost']}, eval_runs.csv {best_100}")
        check(r["search_cost"] <= best_100 * (1 + SELECTION_MARGIN), f"{r['label']}: cost outside the margin of the selection")
        if isclose(r["search_cost"], rule_100, rel_tol=TOLERANCE):
            exceptions[r["arm"], "equal to rule_100"] += 1
            continue
        reason = "initial rule reported" if r["program_id"].startswith("initial_") else "simpler rule within 1% reported"
        exceptions[r["arm"], reason] += 1
        print(f"   {r['label']}: reported {r['search_cost']:.6f} ({r['program_id']}), rule_100 {rule_100:.6f}, "
              f"{100 * (r['search_cost'] / rule_100 - 1):+.3f}%: {reason}")
    print(f"3. the lowest cost equals best_100 in all {len(rows)} runs; cost of the reported rule against rule_100: {dict(exceptions)}")

    # 4. base model at 400 calls: the rule of the final evaluation of the main campaign
    same = without = 0
    for i, r in enumerate(rows):
        if r["arm"] != "base":
            continue
        found = campaign.find(r["setting"], RULE, run=r["run"], folder=r["folder"])
        if not found:
            without += 1
            print(f"   {r['run_folder']}: no record of the main campaign")
            continue
        at_400 = select_at(folders[i], 400)
        check(at_400["program"] == full[i]["program"], f"{r['label']}: cut at 400 calls and full run differ")
        check(len(found) == 1 and found[0]["key"] == Target(r["setting"], RULE, at_400["program"]).key
              and found[0]["program"] == at_400["program"], f"{r['label']}: the main campaign evaluated another rule")
        same += 1
    evaluated = {x["key"] for x in campaign.rows}
    repeated = Counter(r["arm"] for r, k in zip(rows, keys) if k in evaluated)
    print(f"4. base model at 400 calls: {same} rules identical to the records in {CAMPAIGN.relative_to(ROOT)}, {without} without a record; "
          f"rules at {BUDGET} calls that have a record there: {dict(repeated)}")

    # exactness of the cut: calls up to 100 that were processed after a call beyond 100
    touched = [(r["label"], l) for r, (l, chosen) in zip(rows, late) if any(f"c{i:04d}" == chosen for i in l)]
    print(f"5. runs in which a call up to {BUDGET} was processed after a later one: {sum(bool(l) for l, _ in late)}; reported rule among these calls: {touched}")

    args.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
