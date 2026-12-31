"""Origin of the training data, split of the settings and construction of the pools."""
import copy
import json
from pathlib import Path

import numpy as np
import pytest

from evoim.finetune import dataset as d
from evoim.finetune import records as rec
from evoim.finetune.split import HELD_OUT, TRAIN, part

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/finetune"
A_RULE = "PARAMS = {}\n\ndef policy(assets, system, t, memory, c):\n    return assets['pf'], assets['pf']"


def header(name="gemma-4-12b", **engine):
    model, hosts, _ = rec.ENGINES.get(name, (name, ("https://api.example.com",), ()))
    return {"run_id": f"owf_1__{name}__s1", "setting": "owf_1", "prompt_version": rec.PROMPT_VERSION, "source_hash": rec.SOURCE_HASH,
            "engine": {"name": name, "model": model, "kind": "openai", "base_url": hosts[0] + "/v1", "training_use": True, **engine},
            "config": {"initial_files": [], "card_file": "", "feedback_groups": ["breakdown"]}}


def record(i, cost, engine="gemma-4-12b", parent="initial_threshold", quoted=A_RULE, **changes):
    prompt = f"TASK\nPARENT RULE (cost 1, complexity 0)\n```python\n{quoted}\n```\n\nTASK\nx"
    return {"run_id": f"owf_1__{engine}__s1", "iteration": i, "program_id": f"c{i:04d}" if i else "initial_threshold", "engine": engine if i else "",
            "kind": "new", "task": "edit", "parent_ids": [parent] if i else [], "finish_reason": "stop", "valid": True, "stage3_cost": cost,
            "stage3_se": 0.1, "duplicate_of": "", "prompt_tokens": 1, "response": f"answer {i}", "program_text": f"x = {i}",
            "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": prompt}], **changes}


def run(records, engine="gemma-4-12b", setting="owf_1"):
    return rec.Run("runs/x", {**header(engine), "setting": setting}, records, {"initial_threshold": rec.normalized(A_RULE)})


# ---------------------------------------------------------------- origin
def test_allowed_engines_are_exactly_two():
    assert set(rec.ENGINES) == {"gemma-4-12b", "deepseek-flash"}


@pytest.mark.parametrize("name", ["claude-haiku-5-5", "claude-sonnet-5-6", "scripted", "variant_stored"])
def test_other_engine_in_header_is_refused(name):
    with pytest.raises(rec.OriginError):
        rec.check_header(header(name))


def test_disguised_engine_is_refused():
    with pytest.raises(rec.OriginError):
        rec.check_header(header(model="claude-haiku-5-5"))
    with pytest.raises(rec.OriginError):
        rec.check_header(header(base_url="https://api.example.com"))
    with pytest.raises(rec.OriginError):
        rec.check_header(header(), "runs/study/haiku/x")
    rec.check_header(header(), "runs/study/gemma/x")
    rec.check_header(header("deepseek-flash"), "runs/finetune/deepseek/x")


def test_foreign_record_or_quoted_rule_is_refused():
    good = [record(0, 10.0), record(1, 9.0)]
    texts = {"initial_threshold": rec.normalized(A_RULE)}
    rec.check_records(header(), good, texts)
    with pytest.raises(rec.OriginError):
        rec.check_records(header(), [good[0], {**good[1], "engine": "claude-haiku-5-5"}], texts)
    with pytest.raises(rec.OriginError):
        rec.check_records(header(), [good[0], {**good[1], "engine": "deepseek-flash"}], texts)
    with pytest.raises(rec.OriginError):
        rec.check_records(header(), [good[0], record(1, 9.0, quoted="PARAMS = {}\nfrom_elsewhere = 1")], texts)


def test_source_folders_hold_only_allowed_engines():
    for folder in rec.SOURCES:
        for path in (ROOT / folder).glob("*/run.json"):
            assert json.loads(path.read_text())["engine"]["name"] in rec.ENGINES


# ---------------------------------------------------------------- split
def test_split():
    assert len(TRAIN) == 23 and len(HELD_OUT) == 20 and not set(TRAIN) & set(HELD_OUT)
    for name in ("struct_uc_50", "owf_25_cc", "Cologne-v1", "population_cost", "pop_test_owf_00", "unknown"):
        assert part(name) == "held-out"


def test_held_out_run_gives_no_examples():
    with pytest.raises(ValueError):
        d.supervised(run([record(0, 10.0)], setting="struct_uc_50"))
    with pytest.raises(ValueError):
        d.preferences(run([record(0, 10.0)], setting="owf_25"), np.random.default_rng(1))


# ---------------------------------------------------------------- pools
def test_supervised_pools():
    rows = d.supervised(run([record(0, 10.0), record(1, 9.95), record(2, 9.0), record(3, 9.5), record(4, None), record(5, 8.0, duplicate_of="c0002"),
                             record(6, 9.1, parent="c0002"), record(7, 5.0, valid=False), record(8, 5.0, finish_reason="length")]))
    assert {r["id"].split("/")[1]: r["pools"] for r in rows} == {"c0001": ["best_of_run"], "c0002": ["improved", "best_of_run"], "c0003": ["improved"]}
    assert [r["strict"] for r in rows] == [False, True, True]


def test_pairs():
    records = [record(0, 10.0)] + [record(i, c) for i, c in enumerate((5.0, 5.1, 9.0, 9.1), 1)] + [record(9, None, valid=False)]
    cost, validity = d.preferences(run(records), np.random.default_rng(1))
    assert len(cost) == 2 and all(p["rejected_cost"] - p["chosen_cost"] > 2 * 0.1 * 2 ** 0.5 and p["match"] == "same_prompt" for p in cost)
    used = [h for p in cost + validity for h in (p["chosen_hash"], p["rejected_hash"])]
    assert len(used) == len(set(used))
    close = [record(0, 10.0), record(1, 5.0), record(2, 5.2)]
    assert d.preferences(run(close), np.random.default_rng(1))[0] == []


# ---------------------------------------------------------------- the data set on disk
needs_data = pytest.mark.skipif(not (DATA / "manifest.json").exists(), reason="data set not built")


@needs_data
def test_data_files():
    manifest = json.loads((DATA / "manifest.json").read_text())
    hashes = {"train": set(), "val": set()}
    for name in manifest["files"]:
        side = "val" if name.endswith("_val.jsonl") else "train"
        for line in (DATA / name).open():
            r = json.loads(line)
            assert r["engine"] in rec.ENGINES and r.get("rejected_engine", r["engine"]) == r["engine"]
            assert r["engine"] in r["run_id"] and r["setting"] in TRAIN
            assert (r["run_id"] in manifest["validation_runs"]) == (side == "val")
            assert "claude" not in line.lower() and "haiku" not in line.lower() and "sonnet" not in line.lower()
            hashes[side] |= {r[k] for k in ("rule_hash", "chosen_hash", "rejected_hash") if k in r}
    assert hashes["val"] and not hashes["train"] & hashes["val"]


@needs_data
def test_no_rule_of_an_excluded_engine():
    """Neither an answer nor a rule quoted in a prompt has the text of a rule that an excluded engine wrote."""
    foreign = rec.foreign_programs(ROOT)
    assert len(foreign) > 1000
    manifest = json.loads((DATA / "manifest.json").read_text())
    for name in manifest["files"]:
        for line in (DATA / name).open():
            r = json.loads(line)
            assert not foreign & {r[k] for k in ("rule_hash", "chosen_hash", "rejected_hash") if k in r}, r["id"]
            for text in rec.quoted_rules(r["messages"]):
                h = rec.text_hash(rec.normalized(text))
                assert h not in foreign, r["id"]


def test_changed_record_is_noticed():
    r = copy.deepcopy(record(1, 9.0))
    r["messages"][1]["content"] = r["messages"][1]["content"].replace("PARENT RULE", "OTHER RULE")
    with pytest.raises(rec.OriginError):
        rec.check_records(header(), [r], {"initial_threshold": rec.normalized(A_RULE)})
