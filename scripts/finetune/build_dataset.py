"""Stored answers with their own requests, the training data of the two compared variants, and preference pairs.

    python scripts/finetune/build_dataset.py --engines gemma-4-12b      variant without relabeling
    python scripts/finetune/build_dataset.py                            with the searches of DeepSeek V4.1 Flash in runs/finetune/deepseek

The variants use the rows of sft_train.jsonl that pass ``strict`` of ``evoim/finetune/train.py``.
"""
import argparse
import hashlib
import json
import subprocess
import sys
import zlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from evoim.finetune import dataset as d  # noqa: E402
from evoim.finetune.records import (ENGINES, LOCAL_ENGINE, PROMPT_VERSION, SOURCE_HASH, SOURCES, OriginError,  # noqa: E402
                                    check_header, finished, foreign_programs, load_run, normalized, quoted_rules, text_hash)
from evoim.finetune.split import HELD_OUT, TRAIN, part  # noqa: E402


def write(path: Path, rows: list) -> dict:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    return {"rows": len(rows), "bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", type=Path, default=ROOT / "data/finetune")
    p.add_argument("--seed", type=int, default=20261227)
    p.add_argument("--validation", type=float, default=0.05)
    p.add_argument("--engines", nargs="+", default=list(ENGINES), choices=list(ENGINES))
    a = p.parse_args()
    rng = np.random.default_rng(a.seed)

    runs, left_out = [], defaultdict(list)
    for path in sorted((ROOT / "runs").rglob("run.json")):
        folder = path.parent
        header = json.loads(path.read_text())
        name = str(folder.relative_to(ROOT))
        if str(folder.parent.relative_to(ROOT)) not in SOURCES:
            left_out["folder is not a source"].append(name)
        elif part(header["setting"]) != "train":
            left_out["held-out setting"].append(name)
        elif header["engine"]["name"] in ENGINES and header["engine"]["name"] not in a.engines:
            left_out["engine not chosen"].append(name)
        elif not finished(folder):
            left_out["not finished"].append(name)
        else:
            check_header(header, name)                 # a foreign engine in a source folder is an error, not a skip
            runs.append(load_run(folder, ROOT))
    if {r.setting for r in runs} != set(TRAIN):
        raise SystemExit(f"training settings without a finished run: {sorted(set(TRAIN) - {r.setting for r in runs})}")

    engine_of = {r.id: r.header["engine"]["name"] for r in runs}
    # Runs of the base model only: both training variants use the same validation set, and no run of the hosted model is lost.
    validation = d.choose_validation([r for r in runs if engine_of[r.id] == LOCAL_ENGINE], a.validation, rng)
    sft, cost, validity, answers = [], [], [], defaultdict(Counter)
    per_run = {}
    for run in runs:
        s = d.supervised(run)
        c, v = d.preferences(run, np.random.default_rng([a.seed, zlib.crc32(run.id.encode())]))   # not changed by other runs
        sft, cost, validity = sft + s, cost + c, validity + v
        calls = [r for r in run.records if r["iteration"]]
        per_run[run.id] = {"setting": run.setting, "engine": engine_of[run.id], "folder": run.folder, "supervised": len(s), "cost_pairs": len(c), "validity_pairs": len(v)}
        answers[engine_of[run.id]].update(calls=len(calls), valid=sum(r["valid"] for r in calls), repeated_structure=sum(bool(r["duplicate_of"]) for r in calls),
                       too_costly=sum(r["valid"] and r["stage3_cost"] is None for r in calls), scored=sum(map(d.scored, calls)),
                       cut_at_length=sum(r["finish_reason"] != "stop" for r in calls))

    dropped = {}
    sft, dropped["supervised, same rule text in a setting"] = d.drop_repeats(sft, lambda r: (r["setting"], r["rule_hash"]))
    cost, dropped["cost pairs, same two rule texts in a setting"] = d.drop_repeats(cost, lambda r: (r["setting"], r["chosen_hash"], r["rejected_hash"]))
    validity, dropped["validity pairs, same two rule texts in a setting"] = d.drop_repeats(validity, lambda r: (r["setting"], r["chosen_hash"], r["rejected_hash"]))

    # The origin of every row is checked above. In addition, a row leaves the data when its answer or a rule in its prompt
    # has by coincidence the exact text of a rule of an excluded engine (simple rules are found by several models).
    foreign = foreign_programs(ROOT)
    clean = lambda r: not foreign & ({r[k] for k in ("rule_hash", "chosen_hash", "rejected_hash") if k in r}  # noqa: E731
                                     | {text_hash(normalized(q)) for q in quoted_rules(r["messages"])})
    sizes = [len(sft), len(cost), len(validity)]
    sft, cost, validity = ([r for r in rows if clean(r)] for rows in (sft, cost, validity))
    dropped["answer or quoted rule with the text of a rule of an excluded engine"] = sum(sizes) - len(sft) - len(cost) - len(validity)

    # exact rule texts of the validation runs do not occur as an answer in training
    hashes = lambda r: {r[k] for k in ("rule_hash", "chosen_hash", "rejected_hash") if k in r}  # noqa: E731
    held = set().union(*(hashes(r) for rows in (sft, cost, validity) for r in rows if r["run_id"] in validation))
    splits, leak = {}, 0
    for name, rows in (("sft", sft), ("pairs_cost", cost), ("pairs_validity", validity)):
        kept = [r for r in rows if r["run_id"] not in validation and not hashes(r) & held]
        splits[f"{name}_val"] = [r for r in rows if r["run_id"] in validation]
        leak += len(rows) - len(kept) - len(splits[f"{name}_val"])
        splits[f"{name}_train"] = kept
    dropped["training rows with an answer of a validation run"] = leak
    for s in ("train", "val"):
        before = len(splits[f"pairs_validity_{s}"])
        of = lambda rows, e: [r for r in rows if r["engine"] == e]  # noqa: E731
        splits[f"pairs_validity_{s}"] = [r for i, e in enumerate(a.engines) for r in d.cap(
            of(splits[f"pairs_validity_{s}"], e), int(d.VALIDITY_SHARE * len(of(splits[f"pairs_cost_{s}"], e))), np.random.default_rng([a.seed, i]))]
        dropped[f"validity pairs above the cap, {s}"] = before - len(splits[f"pairs_validity_{s}"])

    for rows in splits.values():
        for r in rows:
            if r["engine"] not in ENGINES or r.get("rejected_engine", r["engine"]) != r["engine"] or r["setting"] in HELD_OUT:
                raise OriginError(r["id"])

    a.out.mkdir(parents=True, exist_ok=True)
    files = {f"{name}.jsonl": write(a.out / f"{name}.jsonl", rows) for name, rows in splits.items()}
    train = splits["sft_train"]
    count = lambda rows, cs, cp, cv, n: {  # noqa: E731
        "runs": n, "supervised": len(rows), "improved": sum("improved" in r["pools"] for r in rows),
        "best_of_run": sum("best_of_run" in r["pools"] for r in rows), "strict": sum(r["strict"] for r in rows),
        "strict_or_best": sum(r["strict"] or "best_of_run" in r["pools"] for r in rows),
        "from_initial_parent": sum(r["from_initial_parent"] for r in rows), "pairs_cost": len(cs), "pairs_validity": len(cv),
        "pairs_same_prompt": cp}
    tables = {}
    for e in a.engines:
        tables[e] = {}
        for s in TRAIN:
            mine = lambda rows: [r for r in rows if r["setting"] == s and r["engine"] == e]  # noqa: E731, B023
            cs = mine(splits["pairs_cost_train"])
            tables[e][s] = count(mine(train), cs, sum(r["match"] == "same_prompt" for r in cs), mine(splits["pairs_validity_train"]),
                                 sum(r.setting == s and engine_of[r.id] == e for r in runs))
    manifest = {
        "seed": a.seed, "engines": {e: sum(v == e for v in engine_of.values()) for e in a.engines}, "prompt_version": PROMPT_VERSION, "source_hash": SOURCE_HASH,
        "runs": len(runs), "validation_runs": validation, "answers": {e: dict(c) for e, c in answers.items()}, "dropped": dropped, "files": files,
        "training_rows_per_setting": tables,
        "totals": {e: {k: sum(t[k] for t in table.values()) for k in next(iter(table.values()))} for e, table in tables.items()},
        "tasks": dict(Counter(r["task"] for r in train)), "kinds": dict(Counter(r["kind"] for r in train)),
        "per_run": per_run, "runs_left_out": dict(left_out),
        "rules_of_excluded_engines_checked": len(foreign),
        "commit": subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
    }
    (a.out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(json.dumps({k: manifest[k] for k in ("runs", "validation_runs", "answers", "dropped", "totals", "engines", "tasks", "kinds")}, indent=1))
    for e, table in tables.items():
        for s, t in table.items():
            print(f"{e:15}{s:30}", t)


if __name__ == "__main__":
    main()
