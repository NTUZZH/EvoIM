"""Supervised examples and preference pairs from finished searches.

Supervised pools
    ``improved``     valid answers whose tuned cost is at least 1% below the cost of the first parent
    ``best_of_run``  valid answers that became the best rule of their run when they were scored
    Every example carries tags; ``strict`` marks an answer that is also at least 2% below the better tuned initial
    rule of its run. The tag matters because an answer to a poor parent can improve it and still be a poor rule.

Preference pools
    ``cost``         two answers whose stage-3 costs differ by more than two standard errors of the difference
    ``validity``     a valid and an invalid answer; the pool is capped relative to ``cost``
    Answers are compared when they have the same prompt (``same_prompt``) or the same run, parent and task
    (``same_parent``: the prompts then differ in the second rule; the prompt of the better answer is used).
    In a group the answers are divided at the median cost and paired at random; an answer is used at most once.

A repeated structure (``duplicate_of``) is left out: it was not evaluated again and adds no new rule.
"""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

from evoim.finetune.records import normalized, text_hash
from evoim.finetune.split import family, part

MIN_GAIN = 0.01
STRICT_GAIN = 0.02
SIGMAS = 2.0
VALIDITY_SHARE = 0.25                    # largest size of the validity pool relative to the cost pool


def usable(r: dict) -> bool:
    return r["iteration"] > 0 and r["finish_reason"] == "stop" and bool(r["response"].strip())


def scored(r: dict) -> bool:
    return usable(r) and r["valid"] and r["stage3_cost"] is not None and not r["duplicate_of"]


def prompt_hash(messages: list[dict]) -> str:
    return text_hash("\x00".join(m["role"] + "\x01" + m["content"] for m in messages))


def _base(run, r: dict) -> dict:
    return {"run_id": run.id, "setting": run.setting, "family": family(run.setting), "engine": r["engine"],
            "prompt_hash": prompt_hash(r["messages"]), "task": r["task"], "kind": r["kind"],
            "parent_ids": r["parent_ids"], "logged_prompt_tokens": r["prompt_tokens"]}


def supervised(run) -> list[dict]:
    if part(run.setting) != "train":
        raise ValueError(f"{run.setting} is a held-out setting")
    cost = {r["program_id"]: r["stage3_cost"] for r in run.records if r["valid"] and r["stage3_cost"] is not None}
    initial = min(c for p, c in cost.items() if p.startswith("initial_"))
    final = min(cost.values())
    best, out = initial, []
    for r in run.records:
        if not scored(r):
            continue
        c, parent = r["stage3_cost"], cost[r["parent_ids"][0]]
        pools = ["improved"] if c <= (1 - MIN_GAIN) * parent else []
        if c < best:
            pools.append("best_of_run")
            best = c
        if pools:
            out.append({**_base(run, r), "id": f"{run.id}/{r['program_id']}", "pools": pools,
                        "strict": c <= (1 - STRICT_GAIN) * initial, "from_initial_parent": r["parent_ids"][0].startswith("initial_"),
                        "cost": c, "cost_se": r["stage3_se"], "gain_on_parent": 1 - c / parent,
                        "gain_on_initial": 1 - c / initial, "above_final_best": c / final - 1,
                        "messages": r["messages"], "answer": r["response"].strip(),
                        "rule_hash": text_hash(normalized(r["program_text"]))})
    return out


def _pair(run, better: dict, worse: dict, pool: str, match: str) -> dict:
    return {**_base(run, better), "id": f"{run.id}/{better['program_id']}-{worse['program_id']}", "pool": pool,
            "match": match, "chosen_cost": better["stage3_cost"], "rejected_cost": worse["stage3_cost"],
            "chosen_se": better["stage3_se"], "rejected_se": worse["stage3_se"], "rejected_engine": worse["engine"],
            "messages": better["messages"], "chosen": better["response"].strip(), "rejected": worse["response"].strip(),
            "chosen_hash": text_hash(normalized(better["program_text"])),
            "rejected_hash": text_hash(normalized(worse["program_text"]))}


def separated(a: dict, b: dict) -> bool:
    """True when the cost of ``a`` is below the cost of ``b`` by more than two standard errors of the difference."""
    return b["stage3_cost"] - a["stage3_cost"] > SIGMAS * math.hypot(a["stage3_se"] or 0.0, b["stage3_se"] or 0.0)


def preferences(run, rng) -> tuple[list[dict], list[dict]]:
    """Cost pairs and validity pairs of a run."""
    if part(run.setting) != "train":
        raise ValueError(f"{run.setting} is a held-out setting")
    answers = [r for r in run.records if usable(r) and r["kind"] == "new"]
    cost_pairs, validity_pairs, used = [], [], set()
    keys = {"same_prompt": lambda r: prompt_hash(r["messages"]), "same_parent": lambda r: (r["parent_ids"][0], r["task"])}
    for match, key in keys.items():
        groups = defaultdict(list)
        for r in answers:
            if r["program_id"] not in used:
                groups[key(r)].append(r)
        for group in groups.values():
            good = sorted((r for r in group if scored(r)), key=lambda r: r["stage3_cost"])
            upper = good[len(good) - len(good) // 2:]
            lower = [good[i] for i in rng.permutation(len(good) // 2)]
            for a, b in zip(lower, upper):
                if separated(a, b):
                    cost_pairs.append(_pair(run, a, b, "cost", match))
                    used |= {a["program_id"], b["program_id"]}
            bad = [r for r in group if not r["valid"] and not r["duplicate_of"]]
            rest = [r for r in good if r["program_id"] not in used]
            for a, b in zip(rest, bad):
                validity_pairs.append(_pair(run, a, b, "validity", match))
                used |= {a["program_id"], b["program_id"]}
    return cost_pairs, validity_pairs


def choose_validation(runs: list, share: float, rng) -> list[str]:
    """Whole runs for validation: at least one of every family, and at most one of a setting."""
    count = max(1, round(share * len(runs)))
    order = [runs[i] for i in rng.permutation(len(runs))]
    chosen, families, settings = [], set(), set()
    for new_family_only in (True, False):
        for run in order:
            if len(chosen) == count or run.setting in settings or (new_family_only and family(run.setting) in families):
                continue
            chosen.append(run.id)
            families.add(family(run.setting))
            settings.add(run.setting)
    return sorted(chosen)


def drop_repeats(rows: list[dict], key) -> tuple[list[dict], int]:
    seen, out = set(), []
    for row in rows:
        k = key(row)
        if k not in seen:
            seen.add(k)
            out.append(row)
    return out, len(rows) - len(out)


def cap(rows: list[dict], size: int, rng) -> list[dict]:
    if len(rows) <= size:
        return rows
    return [rows[i] for i in np.sort(rng.choice(len(rows), size, replace=False))]
