"""Proposal test: answers of a fine-tuned model and of the base model to the same stored requests.

    P=python; T=scripts/finetune/proposal_test.py
    $P $T --check                                                              no server: 12 stored answers are scored again
    $P $T scripts/finetune/engines/base.yaml scripts/finetune/engines/evoim12b.yaml         test and report
    $P $T --report                                                             report from the stored rows

Requests: the calls 1 to 100 of the base searches (seeds 1 to 3) in 18 held-out settings, without the two settings of
CologneBonnDusseldorf, that show initial rules only and are no repairs. Every request is sent DRAWS times to every model on
the same server, in a mixed order: once with the seed of the search, then with further seeds that are equal for all models.
Every answer passes the code of the search (class SearchRun): extraction, checks, moved numbers,
tuning from the constants of the parent with the budget and the tuner seed of that call, score. The state is that of the
start of the search: only the initial rules are known, and an answer that repeats one of them takes over its stored result.

Criteria, fixed before the test: the share of answers that are valid and more than 5% below the best shown parent is
at least 1.3 times that of the base model, the lower limit of the 90% interval of this ratio is above 1.0, and the share of
valid answers is at most 5 percentage points below that of the base model. Interval: bootstrap in every setting over the
searches, because answers of one search share prompts. The interval over prompt texts is printed for comparison.

Rows: runs/finetune/proposal_test/<model>.jsonl. A stopped test continues with the same command; received answers are not
requested again. Evaluations are deterministic, so the load of the cores does not change a cost.
The rows of the paper are in results/finetune/proposal_test; scripts/finetune/paper_numbers.py computes the shares and intervals from them.
"""
import argparse
import copy
import hashlib
import importlib.util
import json
import os
import random
import signal
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CODE = ROOT                                               # the code of the searches
sys.path.insert(0, str(CODE))
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from evoim import loop  # noqa: E402
from evoim.archive import structure_key  # noqa: E402
from evoim.llm import Answer, EngineConfig, make_client  # noqa: E402
from evoim.loop import Call, EvaluationPool, SearchConfig, SearchRun, read_calls  # noqa: E402

_spec = importlib.util.spec_from_file_location("finetune_split", ROOT / "evoim/finetune/split.py")
split = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(split)

SOURCE_HASH = loop._source_hash()
SETTINGS = tuple(s for s in split.HELD_OUT if not s.startswith("CologneBonnDusseldorf"))
SEEDS, CALLS, DRAWS = (1, 2, 3), 100, 2
GAIN, MIN_RATIO, MIN_LOWER, MAX_VALID_LOSS = 0.05, 1.3, 1.0, 0.05
BASE = "gemma-4-12b"
OUT, REPORT = ROOT / "runs/finetune/proposal_test", ROOT / "results/finetune/proposal_test.md"
KEPT = ("valid", "violation", "violation_kind", "duplicate_of", "declared_numbers", "constants_before", "constants_after", "stage1_cost",
        "stage3_cost", "stage3_se", "complexity", "cpu_seconds", "response_tokens", "finish_reason", "llm_seconds", "program_text", "response")


def use_repository_code() -> None:
    """The processes that score import the package from the working folder first, so this must be the repository."""
    os.chdir(CODE)
    if loop._source_hash() != SOURCE_HASH or Path(loop.__file__).resolve().parents[1] != CODE:
        raise SystemExit("another copy of the package is in use")


def text_hash(messages: list) -> str:
    return hashlib.sha256("\x00".join(m["role"] + "\x01" + m["content"] for m in messages).encode()).hexdigest()[:16]


def stored_requests(folder: Path) -> tuple[list[dict], list[dict]]:
    """Records of the requests of the test and of the initial rules, from a stored base search."""
    records = read_calls(folder)
    return ([r for r in records if r["kind"] == "new" and 0 < r["iteration"] <= CALLS and all(p.startswith("initial_") for p in r["parent_ids"])],
            [r for r in records if r["iteration"] == 0])


def stored_gain(r: dict, initial: list) -> bool:
    best = min(i["stage3_cost"] for i in initial if i["program_id"] in r["parent_ids"])
    return bool(r["valid"] and r["stage3_cost"] is not None and r["stage3_cost"] < (1 - GAIN) * best)


class Scorer(SearchRun):
    """The state of a stored base search before its first call. Records are returned and change nothing."""

    def __init__(self, folder: Path, pool, pending: dict):
        header = json.loads((folder / "run.json").read_text())
        if header["source_hash"] != SOURCE_HASH or header["engine"]["name"] != BASE:
            raise SystemExit(f"{folder.name} is not a search of the base model with this version of the code")
        super().__init__(SearchConfig(**header["config"]), EngineConfig(**{**header["engine"], "ledger": ""}), folder, client=object())
        self.requests, initial = stored_requests(folder)
        for r in initial:
            self._apply(r)
        self.pool = copy.copy(pool)                        # same processes, queue and threads, other setting
        self.pool.spec = self._evaluation_spec()
        self.pending, self.result = pending, None

    def _close_record(self, record: dict) -> None:
        self.result = record

    def call(self, r: dict, draw: int = 0) -> Call:
        """The stored request; draw 0 has the seed that the search sent."""
        key = [self.config.seed, self._setting_key, r["iteration"]] + ([draw] if draw else [])
        seed = int(np.random.default_rng(key).integers(2 ** 31 - 1))
        call = Call(r["iteration"], "new", r["island"], r["task"], r["parent_ids"], r["messages"], seed)
        call.scorer, call.draw = self, draw
        return call

    def row(self, call: Call, arm: str) -> dict:
        r = self.result
        shown = [self.programs[p] for p in call.parents]
        best = min(p.cost for p in shown)
        structure = structure_key(r["program_text"]) if r["program_text"] else ""
        return {"arm": arm, "setting": self.config.setting, "seed": self.config.seed, "call": call.index, "draw": call.draw, "task": call.task,
                "prompt_hash": text_hash(call.messages), "parents": call.parents, "best_parent": best, "request_seed": call.seed,
                "large_gain": bool(r["valid"] and r["stage3_cost"] is not None and r["stage3_cost"] < (1 - GAIN) * best),
                "structure": structure, "repeats_shown_parent": structure in {p.structure for p in shown}, **{k: r[k] for k in KEPT}}


def stored_run(setting: str, seed: int) -> Path:
    name = f"{setting}__large__full__{BASE}__s{seed}"
    return next(p for p in (ROOT / "runs/main/gemma" / name, ROOT / "runs/study/gemma" / name) if p.exists())


def key_of(row: dict) -> tuple:
    return row["arm"], row["setting"], row["seed"], row["call"], row["draw"]


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open()] if path.exists() else []


# ------------------------------------------------------------------------------------------ test
def run(engines: list, workers: int, in_flight: int) -> None:
    configs = {e.name: e for e in (EngineConfig(**yaml.safe_load(Path(f).read_text())) for f in engines)}
    use_repository_code()
    for e in configs.values():
        if e.kind != "openai" or not e.base_url.startswith("http://127.0.0.1:"):
            raise SystemExit(f"{e.name}: only models on the local server are tested")
    same = [{k: v for k, v in asdict(e).items() if k not in ("name", "model", "training_use")} for e in configs.values()]
    if BASE not in configs or len(configs) != 2 or same[0] != same[1]:
        raise SystemExit("two models with equal request settings are needed, one of them the base model")
    OUT.mkdir(parents=True, exist_ok=True)
    clients = {name: make_client(e, "proposal_test") for name, e in configs.items()}
    pending: dict = {}
    pool = EvaluationPool("evoim.backend", {}, workers, 3600.0)
    threads = ThreadPoolExecutor(in_flight, thread_name_prefix="request")
    out, answers, stop = {}, {}, None
    signal.signal(signal.SIGTERM, lambda *_: sys.exit("stopped, the same command continues"))      # "kill PID" ends the workers, too
    try:
        identity = {name: c.identity() for name, c in clients.items()}                  # an error when the server does not offer the model
        (OUT / "header.json").write_text(json.dumps({"engines": {k: e.record() for k, e in configs.items()}, "identity": identity, "draws": DRAWS,
                                                     "calls": CALLS, "source_hash": SOURCE_HASH, "started": time.strftime("%F %T")}, indent=1) + "\n")
        done, received = set(), {}
        for name in configs:
            out[name], answers[name] = loop._Lines(OUT / f"{name}.jsonl"), loop._Lines(OUT / f"{name}_answers.jsonl")
            done |= {key_of(r) for r in out[name].read()}
            received.update({tuple(r["key"]): r["answer"] for r in answers[name].read()})
        searches = [Scorer(stored_run(s, k), pool, pending) for s in SETTINGS for k in SEEDS]
        jobs = [(name, s, r, d) for s in searches for r in s.requests for d in range(DRAWS) for name in configs]
        random.Random(20261230).shuffle(jobs)
        total = len(jobs)
        jobs = [j for j in jobs if (j[0], j[1].config.setting, j[1].config.seed, j[2]["iteration"], j[3]) not in done]
        print(f"{total} answers, {total - len(jobs)} scored before, {len(jobs)} to do", flush=True)

        def request(name, call, key):
            answer = clients[name].complete(call.messages, call.seed)
            answer.text, answer.reasoning = (s.encode("utf-8", "replace").decode() for s in (answer.text, answer.reasoning))
            answers[name].append({"key": key, "answer": asdict(answer)})
            return answer

        def close(call):                                   # writes the row when the record of the call exists
            if call.scorer.result is not None:
                out[call.arm].append(call.scorer.row(call, call.arm))
                call.scorer.result = None
                return 1
            return 0

        jobs.reverse()
        finished, start = 0, time.perf_counter()
        while jobs or pending:
            while jobs and sum(c.answer is None for c in pending.values()) < in_flight and len(pending) < in_flight + 3 * workers:
                name, s, r, d = jobs.pop()
                call = s.call(r, d)
                call.arm, key = name, (name, s.config.setting, s.config.seed, r["iteration"], d)
                if key in received:
                    call.answer = Answer(**received[key])
                    s._receive(call)
                    finished += close(call)
                else:
                    pending[threads.submit(request, name, call, key)] = call
            ready, _ = wait(pending, timeout=5.0, return_when=FIRST_COMPLETED)
            for future in ready:
                call = pending[future]
                call.scorer._advance(future)               # the step of the search: checks an answer, or closes a scored one
                if call.scorer.halt:
                    raise SystemExit(f"stopped, the same command continues: {call.scorer.halt}")
                finished += close(call)
                if finished % 100 == 0 and call not in pending.values():
                    print(f"{time.strftime('%T')} {finished} scored, {len(jobs)} not requested, {time.perf_counter() - start:.0f} s", flush=True)
    except KeyboardInterrupt:
        stop = "stopped, the same command continues"
    finally:
        threads.shutdown(wait=True, cancel_futures=True)
        pool.close()
        for lines in (*out.values(), *answers.values()):
            lines.close()
        for c in clients.values():
            c.close()
    if stop:
        raise SystemExit(stop)


# ------------------------------------------------------------------------------------------ report
def interval(rows: dict, arm: str, unit, level: float = 0.90, samples: int = 20000, seed: int = 1) -> tuple[float, float]:
    """Interval of the ratio of the shares; in every setting the units are drawn with replacement, with all their answers."""
    rng, sums = np.random.default_rng(seed), np.zeros((samples, 4))
    groups: dict = defaultdict(lambda: defaultdict(lambda: np.zeros(4)))
    for column, a in enumerate((arm, BASE)):
        for r in rows[a]:
            groups[r["setting"]][unit(r)][[column, 2 + column]] += r["large_gain"], 1
    for s in sorted(groups):
        table = np.array([groups[s][u] for u in sorted(groups[s])])
        sums += rng.multinomial(len(table), np.full(len(table), 1 / len(table)), samples) @ table
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = (sums[:, 0] / sums[:, 2]) / (sums[:, 1] / sums[:, 3])
    return tuple(float(x) for x in np.quantile(ratio, ((1 - level) / 2, (1 + level) / 2)))


UNITS = {"search": lambda r: r["seed"], "prompt text": lambda r: r["prompt_hash"]}


def measures(rows: list) -> dict:
    n = len(rows)
    programs = [(r["setting"], r["structure"]) for r in rows if r["structure"]]
    return {"answers": n, "large_gain": sum(r["large_gain"] for r in rows) / n, "valid": sum(r["valid"] for r in rows) / n,
            "tuned": sum(r["valid"] and r["stage3_cost"] is not None for r in rows) / n,
            "below_parent": sum(bool(r["valid"] and r["stage3_cost"] is not None and r["stage3_cost"] < r["best_parent"] * (1 - 1e-9)) for r in rows) / n,
            "distinct_structures": len(set(programs)) / max(1, len(programs)), "repeats_shown_parent": sum(r["repeats_shown_parent"] for r in rows) / n}


def judge(rows: dict, arm: str) -> dict:
    """The criteria. ``rows`` maps the name of a model to its rows."""
    mine, base = measures(rows[arm]), measures(rows[BASE])
    ratio = mine["large_gain"] / base["large_gain"] if base["large_gain"] else float("nan")
    limits = {name: interval(rows, arm, unit) for name, unit in UNITS.items()}
    parts = {"ratio of the shares at least 1.3": ratio >= MIN_RATIO, "lower 90% limit above 1.0": limits["search"][0] > MIN_LOWER,
             "valid share at most 5 points lower": mine["valid"] >= base["valid"] - MAX_VALID_LOSS}
    return {"arm": arm, "ratio": ratio, "limits": limits, "parts": parts, "met": all(parts.values()), arm: mine, BASE: base}


def report() -> None:
    arms = [p.stem for p in sorted(OUT.glob("*.jsonl")) if not p.stem.endswith("_answers")]
    rows = {a: read_rows(OUT / f"{a}.jsonl") for a in arms}
    if len(arms) != 2 or BASE not in arms:
        raise SystemExit(f"rows of the base model and one fine-tuned model are needed, found {arms}")
    arm = next(a for a in arms if a != BASE)
    stored = [(s, k, r["iteration"], stored_gain(r, initial), r["valid"]) for s in SETTINGS for k in SEEDS
              for requests, initial in [stored_requests(stored_run(s, k))] for r in requests]
    expected = {(*x[:3], d) for x in stored for d in range(DRAWS)}
    keys = {a: {key_of(r)[1:] for r in rows[a]} for a in arms}
    complete = all(keys[a] == expected and len(rows[a]) == len(expected) for a in arms)
    if not complete:                                       # only for reading: pairs that both models have
        rows = {a: [r for r in rows[a] if key_of(r)[1:] in keys[arm] & keys[BASE]] for a in arms}
    v = judge(rows, arm)
    decision = ("met" if v["met"] else "not met") if complete else "open, the test is not complete"
    lines = [f"# Proposal test of {arm}", "", f"Criteria: **{decision}**", "",
             f"Answers per model: {len(rows[arm])} of {len(expected)}; {len({(r['setting'], r['prompt_hash']) for r in rows[arm]})} prompt texts, "
             f"{len({r['setting'] for r in rows[arm]})} settings, {DRAWS} answers per stored request.", "",
             f"For comparison, not part of the criteria: the {len(stored)} answers of the base model in its searches, one per request, have "
             f"{sum(x[3] for x in stored) / len(stored):.1%} large gains and {sum(x[4] for x in stored) / len(stored):.1%} valid answers.", "",
             f"| Measure | {BASE} | {arm} |", "|---|---|---|"]
    names = {"large_gain": "valid and more than 5% below the best shown parent", "valid": "valid", "tuned": "valid and tuned", "below_parent": "below the best shown parent",
             "distinct_structures": "distinct structures among the programs", "repeats_shown_parent": "structure of a shown parent"}
    lines += [f"| {text} | {v[BASE][k]:.1%} | {v[arm][k]:.1%} |" for k, text in names.items()]
    lines += ["", f"Ratio of the first line: **{v['ratio']:.3f}**. 90% interval by bootstrap in every setting over searches: "
              f"{v['limits']['search'][0]:.3f} to {v['limits']['search'][1]:.3f} (used in the criteria); over prompt texts: "
              f"{v['limits']['prompt text'][0]:.3f} to {v['limits']['prompt text'][1]:.3f}.", ""]
    lines += [f"- {text}: {'yes' if ok else 'no'}" for text, ok in v["parts"].items()]
    lines += ["", f"| Setting | answers | {BASE}, large gain | {arm}, large gain | {BASE}, valid | {arm}, valid |", "|---|---|---|---|---|---|"]
    for s in SETTINGS:
        m = {a: [r for r in rows[a] if r["setting"] == s] for a in arms}
        if m[arm] and m[BASE]:
            x, y = measures(m[BASE]), measures(m[arm])
            lines.append(f"| {s} | {x['answers']} | {x['large_gain']:.1%} | {y['large_gain']:.1%} | {x['valid']:.1%} | {y['valid']:.1%} |")
    text = "\n".join(lines) + "\n"
    REPORT.write_text(text)
    print(text)


# ------------------------------------------------------------------------------------------ check of the scoring
def check(count: int, workers: int, settings=("struct_uc_50", "owf_25", "owf_25_cc")) -> None:
    """Stored answers of the base searches pass the scoring path of the test; all results must equal the stored ones."""
    use_repository_code()
    pending: dict = {}
    pool, bad = EvaluationPool("evoim.backend", {}, workers, 3600.0), 0
    fields = ("valid", "violation", "duplicate_of", "program_text", "constants_after", "stage1_cost", "stage3_cost", "stage3_se", "complexity")
    try:
        each = count // len(settings)
        for s in settings:
            scorer = Scorer(stored_run(s, 1), pool, pending)
            stored = [r for r in scorer.requests if not r["duplicate_of"]]
            tuned, other = ([r for r in stored if (r["valid"] and r["stage3_cost"] is not None) == flag] for flag in (True, False))
            for r in (tuned[:each - 1] + other[:1] + tuned[each - 1:])[:each]:
                call = scorer.call(r)
                call.answer = Answer(text=r["response"], finish_reason=r["finish_reason"], prompt_tokens=r["prompt_tokens"], response_tokens=r["response_tokens"])
                scorer._receive(call)
                while pending:
                    ready, _ = wait(pending, return_when=FIRST_COMPLETED)
                    for future in ready:
                        scorer._advance(future)
                new, scorer.result = scorer.result, None
                differs = [k for k in fields if new[k] != r[k]]
                bad += bool(differs)
                print(f"{s:16} {r['program_id']} {r['task']:8} valid {r['valid']!s:5} stage 1 {r['stage1_cost']} / {new['stage1_cost']}  "
                      f"stage 3 {r['stage3_cost']} / {new['stage3_cost']}  {'DIFFERS in ' + ', '.join(differs) if differs else 'equal'}  "
                      f"cpu {r['cpu_seconds']:.1f} / {new['cpu_seconds']:.1f} s", flush=True)
    finally:
        pool.close()
    print(f"{count - bad} of {count} answers have the stored result in all of: {', '.join(fields)}")
    if bad:
        raise SystemExit(1)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("engines", nargs="*", help="engine files: the base model and one fine-tuned model")
    p.add_argument("--workers", type=int, default=8, help="processes that tune and score")
    p.add_argument("--requests", type=int, default=12, help="requests at the server at a time")
    p.add_argument("--check", action="store_true")
    p.add_argument("--report", action="store_true")
    p.add_argument("--list", action="store_true", help="prints the number of requests per setting")
    a = p.parse_args()
    if a.check:
        return check(12, a.workers)
    if a.list:
        table = {s: [stored_requests(stored_run(s, k))[0] for k in SEEDS] for s in SETTINGS}
        for s, runs in table.items():
            print(f"{s:28} requests {sum(map(len, runs)):4}  prompt texts {len({text_hash(r['messages']) for x in runs for r in x}):3}  tasks {dict(Counter(r['task'] for x in runs for r in x))}")
        n = sum(len(x) for runs in table.values() for x in runs)
        return print(f"{n} requests, {n * DRAWS} answers per model")
    if not a.report:
        if len(a.engines) != 2:
            p.error("two engine files are needed")
        run(a.engines, a.workers, a.requests)
    report()


if __name__ == "__main__":
    main()
