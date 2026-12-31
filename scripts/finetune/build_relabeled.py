"""Builds the relabeled training data of EvoIM-12B: stored prompts with weak parents, answered by strong rules of the same setting.

    python scripts/finetune/build_relabeled.py

Source: finished searches of the local engine in the training settings; no other engine. Validation: the held-back
searches, as wholes (``validation_runs`` in data/finetune/manifest_relabeled.json); they give their own examples by the same recipe.

Part ``relabeled``
    Prompt: a stored request of the task ``new`` whose best shown parent costs more than 10% above the best cost of the setting.
    Target: a stored answer of any search of the setting whose tuned cost is within 5% of this best cost; rules that are also 2%
    below the better initial rule go first, then low cost (in steps of 1%), then low complexity. The answer is used word for
    word, with the constants that the model wrote (the tuner sets them later, as in a search). An answer is a target only if
      - it is a first answer (no repair), valid, tuned, complete, and declares all its numbers itself;
      - its text does not speak of another rule or of an edit (REFERS, EDITED), because its own parents are not shown;
      - its REASON line names cost parts to lower, and the rule does have lower costs in all these parts than the first
        parent of the new prompt. The sentence is then true for the prompt that it is paired with.
Part ``large_gain``
    Stored answers more than 5% below the best parent shown to them and the better tuned initial rule, with their own prompt.
Part ``same_task``
    Prompt: a stored request of the task ``edit`` or ``simplify``. Target: the cheapest answer that another request of the setting
    received for the same task (and the same cost part to lower) on the same first parent rule, equal in text and constants. It is
    at least 5% below the best rule shown in the prompt, cheaper than the first parent in the cost part of the task and in those of
    its REASON line, and meets the task: at most 10 changed lines (edit), a lower complexity (simplify). The rules for the text of
    a target are those of ``relabeled``. Calls 1 to 100 and requests that show only initial rules come first.

Part ``relabeled`` is cut evenly in the settings with the full number of examples when all parts together exceed TOTAL rows.
"""
import argparse
import difflib
import hashlib
import json
import random
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from evoim.archive import structure_key  # noqa: E402
from evoim.finetune import records as origin  # noqa: E402
from evoim.finetune.chat import MAX_TOKENS, answer_ids, prompt_ids, tokenizer  # noqa: E402
from evoim.finetune.dataset import STRICT_GAIN, prompt_hash, scored  # noqa: E402
from evoim.finetune.records import ENGINES, LOCAL_ENGINE, PROMPT_VERSION, SOURCE_HASH, OriginError, finished, load_run, normalized, text_hash  # noqa: E402
from evoim.finetune.split import HELD_OUT, TRAIN, family  # noqa: E402
from evoim.loop import changed_lines  # noqa: E402
from evoim.prompts import _PART_NAMES  # noqa: E402

WEAK, STRONG, LARGE = 0.10, 0.05, 0.05
PER_SETTING = 100                        # largest number of relabeled examples of a setting
PER_SETTING_VAL = 25
PER_TARGET = 4                           # uses of one structure as a target, relabeled and same_task together
PER_SETTING_TASK, PER_SETTING_TASK_VAL = 60, 15          # largest number of same_task examples of a setting
ALL_TASK = 600                           # and of all settings
TOTAL = 2500                             # rows of the training set; only the part "relabeled" gives way
TASK_LINES = 10                          # line limit of the task "edit"
PER_PROMPT = 4                           # uses of one prompt text, or as often as the searches sent it when that is more
EARLY = 100

REFERS = re.compile(r"parent|previous|second rule|original|existing|current (rule|logic|policy)|expert|heuristic|feedback|baseline", re.I)
EDITED = re.compile(r"simplif|complexity|than before|instead of|\bnow\b|unchanged|maintain|\bkeep(ing)?\b|remov|consolidat|refin|merg|\badded\b|"
                    r"tightened|increased|decreased|reduced|lowered|raised|changed|adjusted|modified|stricter|"
                    r"\b(more|less) (aggressive|conservative|selective|restrictive|strict)|\b(new|change)\s*:", re.I)
LOWER = re.compile(r"^(reduc|lower|minimi|cut|decreas|limit|avoid|prevent)\w*\b", re.I)
PARTS = {"inspection": r"inspect", "repair": r"repair", "risk": r"\brisk|failure", "campaign": r"campaign", "replace": r"replac",
         "travel_time": r"travel|traffic", "terminal": r"terminal"}


# records.quoted_rules returns only the last rule of a prompt with two rules (its ".*" runs over line ends), so it is not used here.
QUOTED = re.compile(r"^(?:PARENT|SECOND) RULE \(cost [^\n]*\)\n```python\n(.*?)\n```", re.M | re.S)


def quoted_rules(messages: list) -> list:
    """All parent rules that the user message shows, one or two."""
    return QUOTED.findall(messages[1]["content"])


TASK_PART = re.compile(r"to lower its largest cost part, the ([a-z ]+)\. Keep the rest")


def task_part(messages: list) -> str:
    """Cost part that a request of the task "edit" names, as its key in the records; empty when it names none."""
    found = TASK_PART.search(messages[1]["content"])
    return next(k for k, name in _PART_NAMES.items() if name == found[1]) if found else ""


def named_parts(answer: str) -> frozenset | None:
    """Cost parts that the REASON line promises to lower; None when the answer does not fit another prompt."""
    lines = answer.split("\n")
    if len(lines) < 3 or lines[0] != "```python" or lines[-1] != "```" or answer.count("```") != 2 or not lines[1].startswith("# REASON:"):
        return None
    reason, code = lines[1][len("# REASON:"):].strip(), lines[2:]
    comments = " ".join(m[1] for m in (re.search(r"#(.*)", line) for line in code) if m)
    # words like "stricter" describe a change, which the REASON line may do and a comment in the program may not
    if code[0].startswith("#") or REFERS.search(reason) or REFERS.search(comments) or EDITED.search(comments):
        return None
    if re.search(r"simplif|complexity|unchanged|maintain|\bkeep|remov|consolidat|refin|merg", reason, re.I) or not LOWER.search(reason):
        return None
    aim = re.split(r"\b(?:by|while|through|using|with|via)\b", reason)[0]
    return frozenset(p for p, pattern in PARTS.items() if re.search(pattern, aim, re.I)) or None


def fits(target: dict, prompt: dict) -> bool:
    mine, parent = target["cost_parts"], prompt["parent_cost_parts"]
    return (target["structure"] not in prompt["parent_structures"] and all(p in mine and mine[p] < parent.get(p, 0.0) for p in target["named"]))


def read_setting(folders: list) -> tuple[list, list, list, float]:
    """Requests, tuned answers, large gains and the best cost of a setting, in short form."""
    prompts, answers, gains, best = [], [], [], np.inf
    for folder in folders:
        run = load_run(folder, ROOT)                                    # checks the origin of the run, its records and quoted rules
        if run.header["engine"]["name"] != LOCAL_ENGINE:
            raise OriginError(f"{run.id}: {run.header['engine']['name']}")
        by_id = {r["program_id"]: r for r in run.records if r["valid"] and r["stage3_cost"] is not None}
        initial = min(r["stage3_cost"] for p, r in by_id.items() if p.startswith("initial_"))
        best = min(best, *(r["stage3_cost"] for r in by_id.values()))
        own_rules = set(run.rendered.values())
        structure = {p: structure_key(r["program_text"]) for p, r in by_id.items()}
        for r in run.records:
            if not r["iteration"] or r["kind"] != "new":
                continue
            parents = [by_id[p] for p in r["parent_ids"]]
            shown = min(p["stage3_cost"] for p in parents)
            quoted = quoted_rules(r["messages"])
            if len(quoted) != len(parents) or any(normalized(q) not in own_rules for q in quoted):
                raise OriginError(f"{run.id} {r['program_id']}: a quoted rule is not a program of this run")
            common = {"run_id": run.id, "program_id": r["program_id"], "iteration": r["iteration"], "initial_cost": initial}
            first = text_hash(normalized(quoted[0]))
            part = task_part(r["messages"]) if r["task"] == "edit" else ""
            common.update(task=r["task"], key=(r["task"], first, part))
            prompts.append({**common, "first_rule": quoted[0], "first_complexity": parents[0]["complexity"], "task_part": part, "messages": r["messages"], "prompt_hash": prompt_hash(r["messages"]), "parent_ids": r["parent_ids"], "best_parent": shown,
                            "first_parent": parents[0]["stage3_cost"], "parent_cost_parts": parents[0]["cost_parts"],
                            "parent_structures": [structure[p] for p in r["parent_ids"]], "prompt_tokens": r["prompt_tokens"]})
            if not scored(r):
                continue
            own = {**common, "cost": r["stage3_cost"], "cost_se": r["stage3_se"], "complexity": r["complexity"],
                   "structure": structure[r["program_id"]], "cost_parts": r["cost_parts"], "answer": r["response"].strip(),
                   "rule_hash": text_hash(normalized(r["program_text"])), "program_text": r["program_text"]}
            named = named_parts(own["answer"]) if not r["declared_numbers"] else None
            answers.append({**own, "named": named, "declared": not r["declared_numbers"], "strict": own["cost"] <= (1 - STRICT_GAIN) * initial})
            if own["cost"] < (1 - LARGE) * min(shown, initial):
                gains.append({**own, "messages": r["messages"], "prompt_hash": prompt_hash(r["messages"]), "parent_ids": r["parent_ids"],
                              "best_parent": shown, "first_parent": parents[0]["stage3_cost"], "prompt_tokens": r["prompt_tokens"]})
    return prompts, answers, gains, best


def row(setting: str, part: str, prompt: dict, target: dict, task: str, best: float) -> dict:
    """An example with the fields of build_dataset.py; costs belong to the target, parents to the prompt."""
    c = target["cost"]
    return {"run_id": prompt["run_id"], "setting": setting, "family": family(setting), "engine": LOCAL_ENGINE,
            "prompt_hash": prompt["prompt_hash"], "task": task, "kind": "new", "parent_ids": prompt["parent_ids"],
            "logged_prompt_tokens": prompt["prompt_tokens"],
            "id": f"{prompt['run_id']}/{prompt['program_id']}" + (f"<-{target['run_id']}/{target['program_id']}" if part != "large_gain" else ""),
            "pools": [part], "strict": c <= (1 - STRICT_GAIN) * target["initial_cost"],
            "from_initial_parent": prompt["parent_ids"][0].startswith("initial_"), "cost": c, "cost_se": target["cost_se"],
            "gain_on_parent": 1 - c / prompt["first_parent"], "gain_on_initial": 1 - c / target["initial_cost"],
            "above_final_best": c / best - 1, "target_run_id": target["run_id"], "iteration": prompt["iteration"],
            "gain_on_best_shown": 1 - c / prompt["best_parent"], "complexity": target["complexity"], "structure": target["structure"],
            "messages": prompt["messages"], "answer": target["answer"], "rule_hash": target["rule_hash"]}


def ranked(answers: list, best: float) -> list:
    """Strong rules that can stand alone: one per structure; cost in steps of 1%, then complexity; the searches take turns.

    A rule that is not also 2% below the better initial rule (``strict``, as in build_dataset.py) comes after all others.
    """
    queue = defaultdict(list)
    strong = [a for a in answers if a["named"] and a["cost"] <= (1 + STRONG) * best]
    for a in sorted(strong, key=lambda a: (int((a["cost"] / best - 1) / 0.01), a["complexity"], a["run_id"], a["program_id"])):
        queue[a["run_id"]].append(a)
    out, seen = [], set()
    while any(queue.values()):
        for run in sorted(queue):
            while queue[run]:
                a = queue[run].pop(0)
                if a["structure"] not in seen:
                    seen.add(a["structure"])
                    out.append(a)
                    break
    return sorted(out, key=lambda a: not a["strict"])                      # stable: keeps the order inside the two classes


def same_task(setting: str, prompts: list, answers: list, best: float, size: int, rng: random.Random, taken: set) -> tuple[list, dict]:
    """Examples of the part same_task, and the requests that pass each condition before the caps."""
    pool, steps = defaultdict(list), {k: [] for k in ("requests", "another answer", "5% below", "task met", "parts lower", "numbers declared", "text fits")}
    for x in sorted(answers, key=lambda x: (x["cost"], x["complexity"], x["run_id"], x["program_id"])):
        pool[x["key"]].append(x)
    asked, found = sorted((p for p in prompts if p["task"] != "new"), key=lambda p: (p["run_id"], p["program_id"])), []
    for p in asked:
        first = p["parent_cost_parts"]
        met = lambda x: (changed_lines(p["first_rule"], x["program_text"]) <= TASK_LINES if p["task"] == "edit" else x["complexity"] < p["first_complexity"])  # noqa: E731, B023
        lower = lambda x: not p["task_part"] or x["cost_parts"].get(p["task_part"], 0.0) < first.get(p["task_part"], 0.0)  # noqa: E731, B023
        tests = (lambda x: (x["run_id"], x["program_id"]) != (p["run_id"], p["program_id"]), lambda x: x["cost"] <= (1 - LARGE) * p["best_parent"],  # noqa: B023
                 met, lower, lambda x: x["declared"], lambda x: x["named"] and fits(x, p))  # noqa: B023
        left = pool[p["key"]]
        steps["requests"].append(p)
        for name, ok in zip(list(steps)[1:], tests):
            left = [x for x in left if ok(x)]
            if not left:
                break
            steps[name].append(p)
        if left:
            found.append((p, left))
    rng.shuffle(found)
    initial = lambda p: all(q.startswith("initial_") for q in p["parent_ids"])  # noqa: E731
    found.sort(key=lambda f: (-(f[0]["iteration"] <= EARLY) - initial(f[0]), f[0]["iteration"] > EARLY))
    uses, out = Counter(), []
    for p, left in found:
        t = next((x for x in left if uses[x["structure"]] < PER_TARGET and (p["prompt_hash"], x["rule_hash"]) not in taken), None)
        if t and len(out) < size:
            uses[t["structure"]] += 1
            taken.add((p["prompt_hash"], t["rule_hash"]))
            r = row(setting, "same_task", p, t, p["task"], best)
            r.update(task_part=p["task_part"], changed_lines=changed_lines(p["first_rule"], t["program_text"]), first_complexity=p["first_complexity"], same_key=p["key"] == t["key"])
            out.append(r)
    return out, steps


def relabel(setting: str, prompts: list, answers: list, best: float, size: int, rng: random.Random, used=()) -> list:
    """Pairs prompts and targets. Early prompts come first and keep the frequency with which the searches sent them."""
    weak = sorted((p for p in prompts if p["task"] == "new" and p["best_parent"] > (1 + WEAK) * best), key=lambda p: (p["run_id"], p["program_id"]))
    rng.shuffle(weak)
    sent = Counter(p["prompt_hash"] for p in weak)
    distinct = list({p["prompt_hash"]: p for p in weak}.values())
    order = [p for p in weak if p["iteration"] <= EARLY] + [p for p in weak if p["iteration"] > EARLY]
    order += sorted((p for p in distinct for _ in range(PER_PROMPT)), key=lambda p: p["iteration"] > EARLY)
    targets, uses, prompt_uses, taken, out = ranked(answers, best), Counter(used), Counter(), set(), []
    for p in order:
        if len(out) == size:
            break
        h = p["prompt_hash"]
        if prompt_uses[h] >= max(PER_PROMPT, sent[h]):
            continue
        free = [(not t["strict"], uses[t["structure"]], i) for i, t in enumerate(targets)
                if uses[t["structure"]] < PER_TARGET and (h, t["structure"]) not in taken and fits(t, p)]
        if free:
            t = targets[min(free)[2]]
            uses[t["structure"]] += 1
            prompt_uses[h] += 1
            taken.add((h, t["structure"]))
            out.append(row(setting, "relabeled", p, t, "new", best))
    for i, r in enumerate(out):                                          # a prompt record used again needs an own id
        r["id"] += f"#{i}"
    return out


def quantiles(values) -> str:
    return "min {:.3f}, 10% {:.3f}, median {:.3f}, 90% {:.3f}, max {:.3f}".format(*np.quantile(np.asarray(values, float), (0, .1, .5, .9, 1)))


def copied(tok, rows: list, size: int = 500) -> dict:
    """Share of the answer tokens that stand in a shown parent, in runs of at least 4 tokens."""
    first = either = total = 0
    for r in random.Random(0).sample(rows, min(size, len(rows))):
        answer = tok(r["answer"], add_special_tokens=False)["input_ids"]
        marks = np.zeros((2, len(answer)), bool)
        for j, rule in enumerate(quoted_rules(r["messages"])):
            ids = tok(rule, add_special_tokens=False)["input_ids"]
            for b in difflib.SequenceMatcher(None, ids, answer, autojunk=False).get_matching_blocks():
                if b.size >= 4:
                    marks[j, b.b:b.b + b.size] = True
        first, either, total = first + marks[0].sum(), either + marks.any(0).sum(), total + len(answer)
    return {"examples": min(size, len(rows)), "first_parent": round(float(first / total), 3), "either_parent": round(float(either / total), 3),
            "tokens_per_answer": round(total / min(size, len(rows)), 1)}


def excluded_rules() -> set:
    """Texts of all rules written by any other engine; here the hosted engine of ``ENGINES`` counts as another engine, too."""
    with mock.patch.object(origin, "ENGINES", {LOCAL_ENGINE: ENGINES[LOCAL_ENGINE]}):
        return origin.foreign_programs(ROOT)


def check(train: list, val: list, validation: list, foreign: set, all_val_prompts: set) -> list:
    """Raises when a rule of the split or of the origin is broken; returns the list of the checks."""
    rows = train + val
    done = {
        "every row is written by the local engine": all(r["engine"] == LOCAL_ENGINE and f"__{LOCAL_ENGINE}__" in r["run_id"]
                                                        and f"__{LOCAL_ENGINE}__" in r["target_run_id"] for r in rows),
        "every row is of a training setting, target and prompt of the same one": all(
            r["setting"] in TRAIN and r["setting"] not in HELD_OUT and r["run_id"].split("__")[0] == r["target_run_id"].split("__")[0] == r["setting"] for r in rows),
        "no prompt or target of a validation run in training": not any(r[k] in validation for r in train for k in ("run_id", "target_run_id")),
        "only prompts and targets of validation runs in validation": all(r[k] in validation for r in val for k in ("run_id", "target_run_id")),
        "no prompt text of a validation run in training": not {r["prompt_hash"] for r in train} & all_val_prompts,
        "no rule text or structure of a validation target in training": not any({r[k] for r in train} & {r[k] for r in val} for k in ("rule_hash", "structure")),
        "no answer or quoted rule with the text of a rule of another engine": not any(
            ({r["rule_hash"]} | {text_hash(normalized(q)) for q in quoted_rules(r["messages"])}) & foreign for r in rows),
        "no example occurs twice": len({(r["prompt_hash"], r["rule_hash"]) for r in rows}) == len(rows) == len({r["id"] for r in rows}),
        "relabeled: parents and targets as defined": all(r["cost"] <= (1 + STRONG) * r["cost"] / (1 + r["above_final_best"]) + 1e-9
                                                         and r["cost"] / (1 - r["gain_on_best_shown"]) > (1 + WEAK) * r["cost"] / (1 + r["above_final_best"])
                                                         for r in rows if r["pools"] == ["relabeled"]),
        "same_task: task, parent, cost and size of the change as defined": all(
            r["same_key"] and r["task"] in ("edit", "simplify") and r["gain_on_best_shown"] >= LARGE - 1e-9
            and r["id"].split("<-")[0] != r["id"].split("<-")[1] and (r["changed_lines"] <= TASK_LINES if r["task"] == "edit" else r["complexity"] < r["first_complexity"])
            for r in rows if r["pools"] == ["same_task"]),
        "no structure is a chosen target more often than allowed": max(Counter((r["setting"], r["structure"]) for r in train if r["pools"] != ["large_gain"]).values()) <= PER_TARGET,
    }
    failed = [k for k, ok in done.items() if not ok]
    if failed:
        raise OriginError("; ".join(failed))
    return list(done)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", type=Path, default=ROOT / "data/finetune")
    p.add_argument("--seed", type=int, default=20261230)
    p.add_argument("--examples", type=Path, help="writes examples of every part to this file")
    a = p.parse_args()

    validation = json.loads((ROOT / "data/finetune/manifest_relabeled.json").read_text())["validation_runs"]
    folders = defaultdict(list)
    for source in ENGINES[LOCAL_ENGINE][2]:
        for path in sorted((ROOT / source).iterdir()):
            setting = path.name.split("__")[0]
            if setting in TRAIN and (path / "run.json").exists() and finished(path):
                folders[setting].append(path)
    if set(folders) != set(TRAIN):
        raise SystemExit(f"training settings without a run: {sorted(set(TRAIN) - set(folders))}")

    foreign = excluded_rules()
    clean = lambda r: not ({r["rule_hash"]} | {text_hash(normalized(q)) for q in quoted_rules(r["messages"])}) & foreign  # noqa: E731
    train, val, all_val_prompts, dropped, supply = [], [], set(), Counter(), {}
    kept, steps = {}, {}
    for i, s in enumerate(TRAIN):
        prompts, answers, gains, best = read_setting(folders[s])
        held = lambda rows: [r for r in rows if r["run_id"] in validation]  # noqa: E731
        rest = lambda rows: [r for r in rows if r["run_id"] not in validation]  # noqa: E731
        size = len(answers)
        answers = [x for x in answers if x["rule_hash"] not in foreign]
        dropped["possible targets with the text of a rule of another engine"] += size - len(answers)
        own = lambda rows: {(g["prompt_hash"], g["rule_hash"]) for g in rows}  # noqa: E731
        held_prompts = [x for x in held(prompts) if clean({**x, "rule_hash": ""})]
        rows_val, _ = same_task(s, held_prompts, held(answers), best, PER_SETTING_TASK_VAL, random.Random(f"{a.seed} val task {s}"), own(held(gains)))
        rows_val = relabel(s, held_prompts, held(answers), best, PER_SETTING_VAL, random.Random(f"{a.seed} val {s}"), Counter(r["structure"] for r in rows_val)) + rows_val
        rows_val += [row(s, "large_gain", g, g, g["task"], best) for g in held(gains) if clean(g)]
        val_prompts = {x["prompt_hash"] for x in held(prompts)}
        val_structures = {r["structure"] for r in rows_val}
        size = len(rest(prompts))
        free = [x for x in rest(prompts) if x["prompt_hash"] not in val_prompts and clean({**x, "rule_hash": ""})]
        dropped["prompts whose text also stands in a validation run, or quotes a rule of another engine"] += size - len(free)
        large = [g for g in rest(gains) if clean(g) and g["prompt_hash"] not in val_prompts and g["structure"] not in val_structures]
        dropped["large gains lost to these checks"] += len(rest(gains)) - len(large)
        targets = [x for x in rest(answers) if x["structure"] not in val_structures]
        rows, passed = same_task(s, free, targets, best, PER_SETTING_TASK, random.Random(f"{a.seed} task {i}"), own(large))
        steps[s] = {k: [(p["task"], p["iteration"], all(q.startswith("initial_") for q in p["parent_ids"])) for p in ps] for k, ps in passed.items()}
        weak = [x for x in free if x["task"] == "new" and x["best_parent"] > (1 + WEAK) * best]
        strong = [x for x in rest(answers) if x["cost"] <= (1 + STRONG) * best]
        kept[s] = {"task": rows, "large": large, "weak": weak, "strong": [x for x in strong if x["structure"] not in val_structures], "best": best}
        val, all_val_prompts = val + rows_val, all_val_prompts | val_prompts
        supply[s] = {"best_cost": best, "weak_prompts": len(weak), "distinct": len({x["prompt_hash"] for x in weak}),
                     "distinct_early": len({x["prompt_hash"] for x in weak if x["iteration"] <= EARLY}), "strong_answers": len(strong),
                     "usable_as_target": len(ranked(strong, best)), "relabeled": 0, "large_gain": len(large),
                     "task_qualify": len(steps[s]["text fits"]), "same_task": 0, "validation": len(rows_val)}

    cap = next(c for c in range(PER_SETTING_TASK, -1, -1) if sum(min(c, len(k["task"])) for k in kept.values()) <= ALL_TASK)
    parts = {}
    for i, (s, k) in enumerate(kept.items()):              # a shorter list is the beginning of the longer one
        task = k["task"][:cap]
        parts[s] = relabel(s, k["weak"], k["strong"], k["best"], PER_SETTING, random.Random(f"{a.seed} {i}"), Counter(r["structure"] for r in task)), task
    others = sum(len(task) + len(kept[s]["large"]) for s, (_, task) in parts.items())
    size = lambda c: others + sum(min(c, len(new)) if len(new) == PER_SETTING else len(new) for new, _ in parts.values())  # noqa: E731
    cut = next((c for c in range(PER_SETTING, 0, -1) if size(c) <= TOTAL), 0)
    for s, (new, task) in parts.items():
        new = new[:cut] if len(new) == PER_SETTING else new
        pairs = {(r["prompt_hash"], r["rule_hash"]) for r in new + task}
        rows = new + task + [row(s, "large_gain", g, g, g["task"], kept[s]["best"]) for g in kept[s]["large"] if (g["prompt_hash"], g["rule_hash"]) not in pairs]
        supply[s].update(relabeled=len(new), large_gain=len(rows) - len(new) - len(task), same_task=len(task))
        train += rows
    checks = check(train, val, validation, foreign, all_val_prompts)

    tok, tokens = tokenizer(), {}
    for name, rows in (("train", train), ("val", val)):
        sizes = [(len(prompt_ids(tok, r["messages"])), len(answer_ids(tok, r["answer"]))) for r in rows]
        wrong = sum(n != r["logged_prompt_tokens"] for (n, _), r in zip(sizes, rows))
        if wrong:
            raise SystemExit(f"{wrong} prompts differ in length from the server log")
        total = [sum(x) for x in sizes]
        tokens[name] = {"prompt_mean": round(float(np.mean([x[0] for x in sizes])), 1), "answer_mean": round(float(np.mean([x[1] for x in sizes])), 1),
                        "total_mean": round(float(np.mean(total)), 1), "total_p95": int(np.percentile(total, 95)), "total_max": max(total),
                        "above_limit": sum(n > MAX_TOKENS for n in total), "limit": MAX_TOKENS}

    files = {}
    for name, rows in (("sft_relabeled_train.jsonl", train), ("sft_relabeled_val.jsonl", val)):
        path = a.out / name
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        files[name] = {"rows": len(rows), "bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    A, B, C = ([r for r in train if r["pools"] == [part]] for part in ("relabeled", "large_gain", "same_task"))
    copies = {"relabeled": copied(tok, A), "large_gain": copied(tok, B), "same_task": copied(tok, C), "validation": copied(tok, val)}
    manifest = {"seed": a.seed, "engines": [LOCAL_ENGINE], "prompt_version": PROMPT_VERSION, "source_hash": SOURCE_HASH, "validation_runs": validation,
                "limits": {"weak": WEAK, "strong": STRONG, "large": LARGE, "per_setting": PER_SETTING, "per_target": PER_TARGET, "per_prompt": PER_PROMPT,
                           "same_task_per_setting": cap, "same_task_all": ALL_TASK, "total": TOTAL, "relabeled_in_full_settings": cut},
                "runs": sum(map(len, folders.values())), "files": files, "settings": supply, "dropped": dict(dropped), "checks": checks, "tokens": tokens,
                "copied": copies, "rules_of_other_engines_checked": len(foreign),
                "commit": subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()}
    (a.out / "manifest_relabeled.json").write_text(json.dumps(manifest, indent=1) + "\n")

    print(f"runs {manifest['runs']} (engine {LOCAL_ENGINE} only), validation runs {validation}")
    print(f"training rows {len(train)}: relabeled {len(A)}, large gain {len(B)}, same task {len(C)}; validation rows {len(val)}: "
          f"{dict(Counter(r['pools'][0] for r in val))}")
    print("\nper setting"), print(f"{'setting':29}" + "".join(f"{k:>17}" for k in list(supply[TRAIN[0]])))
    for s, about in supply.items():
        print(f"{s:29}" + "".join(f"{v:17.5g}" for v in about.values()))
    print("\nper family")
    for f in dict.fromkeys(r["family"] for r in train):
        n = [sum(r["family"] == f for r in x) for x in (A, B, val, C)]
        print(f"  {f:26} relabeled {n[0]:5} ({n[0] / len(A):.1%}), large gain {n[1]:4} ({n[1] / len(B):.1%}), same task {n[3]:4} ({n[3] / len(C):.1%}), "
              f"training {n[0] + n[1] + n[3]} ({(n[0] + n[1] + n[3]) / len(train):.1%}), validation {n[2]}")
    span = lambda i: "1-10" if i <= 10 else "11-30" if i <= 30 else "31-100" if i <= 100 else "101-400"  # noqa: E731
    print(f"\nsame task, requests that pass the conditions one after the other, before the caps (at most {cap} per setting, {PER_TARGET} uses of a target)")
    for k in next(iter(steps.values())):
        x = [p for v in steps.values() for p in v[k]]
        print(f"  {k:17} {len(x):6}  tasks {dict(sorted(Counter(p[0] for p in x).items()))}  calls {dict(sorted(Counter(span(p[1]) for p in x).items()))}  only initial rules {sum(p[2] for p in x)}")
    print(f"relabeled examples in a setting with the full number: {cut}")
    initial = lambda r: all(q.startswith("initial_") for q in r["parent_ids"])  # noqa: E731
    print(f"all training rows: only initial rules shown {sum(map(initial, train))} ({sum(map(initial, train)) / len(train):.1%}), calls 1-100 "
          f"{sum(r['iteration'] <= EARLY for r in train) / len(train):.1%}, tasks {dict(Counter(r['task'] for r in train))}")
    for name, rows in (("relabeled", A), ("large gain", B), ("same task", C)):
        calls = Counter(span(r["iteration"]) for r in rows)
        uses, prompts_used = Counter((r["setting"], r["structure"]) for r in rows), Counter(r["prompt_hash"] for r in rows)
        print(f"\n{name}: calls of the prompts {dict(sorted(calls.items()))}; tasks {dict(Counter(r['task'] for r in rows))}")
        print("  only initial rules as parents", sum(all(q.startswith("initial_") for q in r["parent_ids"]) for r in rows), "of", len(rows))
        print("  target cost above the best of the setting:", quantiles([r["above_final_best"] for r in rows]))
        print("  target below the best shown parent:       ", quantiles([r["gain_on_best_shown"] for r in rows]))
        print("  target below the better initial rule:     ", quantiles([r["gain_on_initial"] for r in rows]), "| 2% or more:", sum(r["strict"] for r in rows))
        print("  complexity:", quantiles([r["complexity"] for r in rows]))
        print(f"  distinct target structures {len(uses)}, uses of one structure {dict(sorted(Counter(uses.values()).items()))}; "
              f"distinct prompts {len(prompts_used)}, uses of one prompt {dict(sorted(Counter(prompts_used.values()).items()))}")
        print("  from another search than the prompt:", sum(r["run_id"] != r["target_run_id"] for r in rows))
        print("  tokens copied from a shown parent:", copies[name.replace(" ", "_")])
        if rows is C:
            print("  changed lines (edit):", quantiles([r["changed_lines"] for r in rows if r["task"] == "edit"]), "| cost part named", dict(Counter(r["task_part"] for r in rows)))
    print("\ntokens copied, validation:", copies["validation"])
    print("tokens", json.dumps(tokens))
    print("dropped", dict(dropped))
    print("files", json.dumps(files))
    print("checks passed:"), print("\n".join(f"  {c}" for c in checks))
    if a.examples:
        rng, text = random.Random(a.seed), []
        for r in rng.sample(A, 3) + rng.sample(B, 1) + [x for k in ("edit", "simplify") for x in [r for r in C if r["task"] == k and (r["task_part"] or k != "edit")][:1]]:
            u = r["messages"][1]["content"]
            text.append(f"==== {r['pools'][0]} {r['id']}\ncost {r['cost']:.6g}, {r['above_final_best']:.1%} above the best of the setting, "
                        f"{r['gain_on_best_shown']:.1%} below the best shown parent\n--- prompt (system message left out)\n{u[:300]}\n[...]\n"
                        f"{u[u.index('PARENT RULE'):]}\n--- target\n{r['answer']}\n")
        a.examples.write_text("\n".join(text))


if __name__ == "__main__":
    main()
