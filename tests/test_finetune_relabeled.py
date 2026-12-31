"""Training data of EvoIM-12B, training in parts of an epoch, and the proposal test."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/finetune"))

import build_relabeled as b  # noqa: E402

from evoim.finetune.records import OriginError  # noqa: E402

ANSWER = "```python\n# REASON: {}\nPARAMS = {{}}\n\ndef policy(assets, system, t, memory, c):\n    # {}\n    return assets[\"pf\"], assets[\"pf\"]\n```"


def test_targets_name_the_parts_they_lower():
    parts = lambda reason, comment="Repair logic": b.named_parts(ANSWER.format(reason, comment))  # noqa: E731
    assert parts("Reduce inspection and repair cost by using a risk score.") == {"inspection", "repair"}
    assert parts("Lower risk cost by inspecting early.") == {"risk"}
    assert parts("Use a risk score.") is None                                       # promises nothing that can be checked
    assert parts("Reduce the repairs of the previous rule by a limit.") is None
    assert parts("Simplify the rule.") is None
    assert parts("Reduce risk cost by a score.", "Tightened threshold") is None


def test_target_fits_only_a_prompt_whose_parent_costs_more_in_these_parts():
    target = {"structure": "a", "named": {"risk"}, "cost_parts": {"risk": 2.0, "repair": 9.0}}
    assert b.fits(target, {"parent_structures": ["b"], "parent_cost_parts": {"risk": 3.0, "repair": 1.0}})
    assert not b.fits(target, {"parent_structures": ["b"], "parent_cost_parts": {"risk": 1.0, "repair": 10.0}})
    assert not b.fits(target, {"parent_structures": ["a"], "parent_cost_parts": {"risk": 3.0}})


def test_both_quoted_rules_are_found():
    text = "PARENT RULE (cost 1, complexity 2)\n```python\nA\n```\n\nSECOND RULE (cost 2 (x), complexity 3)\n```python\nB\n```"
    assert b.quoted_rules([{}, {"content": text}]) == ["A", "B"]


def test_same_task_takes_the_cheapest_answer_that_meets_the_task():
    import random
    parent = "PARAMS = {}\n\ndef policy(assets, system, t, memory, c):\n    return assets[\"pf\"], assets[\"pf\"]"
    longer = parent + "\n" + "\n".join(f"    x{i} = {i}" for i in range(12))
    prompt = dict(run_id="s__a", program_id="c1", iteration=5, task="edit", key=("edit", "h", "risk"), first_rule=parent, first_complexity=3, task_part="risk",
                  messages=[], prompt_hash="p", parent_ids=["initial_no_action"], best_parent=100.0, first_parent=100.0,
                  parent_cost_parts={"risk": 80.0, "repair": 20.0}, parent_structures=["parent"], prompt_tokens=1)
    answer = dict(run_id="s__b", program_id="c2", key=prompt["key"], cost=90.0, cost_se=1.0, complexity=2, structure="x", cost_parts={"risk": 60.0, "repair": 30.0},
                  answer="", rule_hash="x", program_text=parent, named=frozenset({"risk"}), declared=True, initial_cost=100.0)
    better = lambda **change: {**answer, "program_id": "c3", "cost": 80.0, "structure": "y", "rule_hash": "y", **change}  # noqa: E731
    pick = lambda *answers: [r["cost"] for r in b.same_task("owf_1", [prompt], list(answers), 80.0, 9, random.Random(0), set())[0]]  # noqa: E731
    assert pick(answer, better()) == [80.0]
    for change in ({"program_text": longer}, {"key": ("edit", "h", "repair")}, {"key": ("edit", "other", "risk")}, {"named": None}, {"declared": False},
                   {"cost_parts": {"risk": 85.0}}, {"run_id": "s__a", "program_id": "c1"}, {"structure": "parent"}):
        assert pick(answer, better(**change)) == [90.0], change
    assert pick({**answer, "cost": 95.5}) == []


def data(name):
    path = ROOT / "data/finetune" / f"sft_relabeled_{name}.jsonl"
    if not path.exists():
        pytest.skip("data set not built")
    return [json.loads(line) for line in path.open()]


@pytest.mark.parametrize("change", [{"engine": "deepseek-flash"}, {"setting": "owf_25"}, "validation run", "validation prompt", "strong", "lines", "own answer"])
def test_a_broken_rule_of_the_split_is_noticed(change):
    train, val = data("train"), data("val")
    validation = json.loads((ROOT / "data/finetune/manifest_relabeled.json").read_text())["validation_runs"]
    prompts = {r["prompt_hash"] for r in val}
    assert len(b.check(train, val, validation, set(), prompts)) == 11
    if change == "validation run":
        change = {"target_run_id": val[0]["target_run_id"]}
    elif change == "validation prompt":
        change = {"prompt_hash": val[0]["prompt_hash"]}
    elif change == "strong":
        change = {"above_final_best": 0.2}
    pool = "same_task" if change in ("lines", "own answer") else "relabeled"
    first = next(i for i, r in enumerate(train) if r["pools"] == [pool] and (pool == "relabeled" or r["task"] == "edit"))
    if change == "lines":
        change = {"changed_lines": 11}
    elif change == "own answer":
        change = {"id": train[first]["id"].split("<-")[0] + "<-" + train[first]["id"].split("<-")[0]}
    train[first] = {**train[first], **change}
    with pytest.raises(OriginError):
        b.check(train, val, validation, set(), prompts)


def test_training_in_parts_equals_training_without_stops(tmp_path, monkeypatch):
    pytest.importorskip("peft")
    import torch
    import train_adapter as w
    if not w.MODEL.exists():
        pytest.skip("no model folder")
    rows = [{"id": str(i), "prompt": [2, 105, 50 + i], "answer": [30 + i, 40, 106]} for i in range(10)]
    result = []
    for parts in (0, 2):
        config, (base, x) = w.t.TrainConfig(name="x", batch_size=2, epochs=2, learning_rate=1e-2, validate_every=1000), w.small_model(1)
        model, folder = w.t.add_lora(base, config), tmp_path / str(parts)
        if parts:
            w.fit_in_parts(model, config, folder, (rows, [], rows[:1], []), parts, x.layer_types)
        else:
            w.t.fit(model, config, folder, rows, [], rows[:1], [])
        result.append(torch.cat([p.detach().flatten() for p in model.parameters() if p.requires_grad]))
    assert torch.equal(*result)
    assert sorted(p.parent.name for p in folder.glob("epoch_*/serve")) == ["epoch_0.5", "epoch_1", "epoch_1.5", "epoch_2"]
    log = [json.loads(line) for line in (folder / "log.jsonl").open()]
    assert [r["step"] for r in log if "val_nll_per_token" in r] == [0, 2, 5, 8, 10]


PROPOSALS = '''
import sys, pathlib
sys.path.insert(0, {scripts!r})
import proposal_test as p
p.SETTINGS, p.SEEDS, p.CALLS, p.DRAWS = ("owf_25",), (1,), 5, 1
p.OUT, p.REPORT = pathlib.Path({out!r}), pathlib.Path({out!r}) / "report.md"
searched = p.Scorer(p.stored_run("owf_25", 1), p.EvaluationPool("evoim.backend", {{}}, 1, 60.0), {{}})
stored = {{searched.call(r).seed: r for r in searched.requests}}
sent = []
class Client:                                            # answers of the stored search instead of a server
    def __init__(self, engine, run_id): self.name = engine.name
    def identity(self): return {{}}
    def close(self): pass
    def complete(self, messages, seed):
        if len(sent) == p.LIMIT: raise p.loop.EngineError("server gone")
        sent.append(self.name)
        r = stored[seed]
        assert r["messages"] == messages
        return p.Answer(text=r["response"], finish_reason=r["finish_reason"])
p.make_client = Client
engines = [{scripts!r} + "/engines/" + n for n in ("base.yaml", "evoim12b.yaml")]
p.LIMIT = 4
try: p.run(engines, 1, 1)
except SystemExit as e: print("STOPPED", e)
first = len(sent); p.LIMIT = 99
p.run(engines, 1, 1)
rows = {{a: p.read_rows(p.OUT / (a + ".jsonl")) for a in ("gemma-4-12b", "evoim12b")}}
print("SENT", first, len(sent), "ROWS", [len(r) for r in rows.values()])
strip = lambda r: {{k: v for k, v in r.items() if k not in ("arm", "cpu_seconds")}}
assert sorted(map(str, map(strip, rows["gemma-4-12b"]))) == sorted(map(str, map(strip, rows["evoim12b"])))
for r in rows["evoim12b"]:
    old = next(x for x in p.read_calls(p.stored_run("owf_25", 1)) if x["iteration"] == r["call"])
    assert r["stage3_cost"] == old["stage3_cost"] and r["valid"] == old["valid"]
p.report()
def made(share, valid=0.95, n=60):
    return [dict(setting=s, seed=k, prompt_hash=str(i % 9), large_gain=i < share * n, valid=i < valid * n, stage3_cost=1.0, best_parent=1.0,
                 structure=str(i), repeats_shown_parent=False) for s in "abcdef" for k in (1, 2, 3) for i in range(n)]
go = lambda a, b: p.judge({{"evoim12b": a, "gemma-4-12b": b}}, "evoim12b")["met"]
assert go(made(0.3), made(0.2)) and not go(made(0.25), made(0.2)) and not go(made(0.3, valid=0.8), made(0.2))
print("JUDGE ok")
'''


def test_proposals_from_answer_to_decision(tmp_path):
    pytest.importorskip("cma")
    if not (ROOT / "runs/main/gemma/owf_25__large__full__gemma-4-12b__s1").exists():
        pytest.skip("the search with the stored answers is not there")
    code = PROPOSALS.format(scripts=str(ROOT / "scripts/finetune"), out=str(tmp_path))
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stderr[-2000:]
    assert "STOPPED" in done.stdout and "JUDGE ok" in done.stdout
    first, total = map(int, done.stdout.split("SENT ")[1].split()[:2])
    assert first == 4 and total == sum(json.loads(done.stdout.split("ROWS ")[1].split("\n")[0]))
    assert "Criteria: **not met**" in (tmp_path / "report.md").read_text()                 # equal answers: ratio 1
