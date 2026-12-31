"""Numbers, tables and plotted values of the Results subsection on the fine-tuned model EvoIM-12B.

    python scripts/finetune/paper_numbers.py               writes paper/numbers_model.tex and three tables
    python scripts/finetune/paper_numbers.py --copied      writes results/finetune/copied_share.json (tokenizer, CPU, output of build_dataset.py)

Searches are read from eval_runs.csv and eval_progress.csv by ``stored`` of eval_searches.py, the proposal test from its rows with the bootstrap of
proposal_test.py. ``load()`` returns everything; paper/figures/src/fig_model.py takes its values from there.
Once final_at_budget.py has written final_at_100.csv and final_at_100_summary.json, the costs of the reported rules on the test episodes enter
the macros \\ModelTestCost... and \\ModelTestSearch... and two tables. ``--inputs`` reads these two files from another folder and ``--out``
writes the results below another folder than paper/. (\\ModelTestSettings to \\ModelTestLevel belong to the proposal test.)
"""
import argparse
import csv
import json
import re
import sys
from math import inf, isinf, log
from pathlib import Path
from statistics import median

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(Path(__file__).parent), str(ROOT)]
DATA, RESULTS, RUN, FIRST = ROOT / "data/finetune", ROOT / "results/finetune", ROOT / "results/finetune/training/evoim12b", ROOT / "results/finetune/training/variant_stored"
COPIED = RESULTS / "copied_share.json"
OURS, BASE, PLAIN = "EvoIM-12B", "Gemma 4 12B", "Without relabeling"
GROUPS = {"structures": "$k$-out-of-$n$", "farms": "Wind farm", "roads": "Road network"}
BUDGET, FULL = 100, 400
LEVEL = 0.95          # level of the reported intervals of the proposal test; its decision rule uses 0.90
EQUAL = 0.05          # percent; changes of at most this size count as equal costs, as in paper/figures/src/make_settings_macros.py


def group(setting: str) -> str:
    return "structures" if setting.startswith("struct") else "farms" if setting.startswith("owf") else "roads"


def lines(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.open()]


# ------------------------------------------------------------------------------------------ copied tokens (tokenizer)
def copied_share() -> None:
    """Share of the target tokens that stand in a shown parent rule, over all rows, with the measure of build_relabeled.py."""
    from build_relabeled import copied
    from evoim.finetune.chat import tokenizer
    tok = tokenizer()
    relabeled = [r for r in lines(DATA / "sft_relabeled_train.jsonl") if r["pools"] == ["relabeled"]]
    stored = [r for r in lines(DATA / "sft_train.jsonl") if r["engine"] == "gemma-4-12b" and (r["strict"] or "best_of_run" in r["pools"])]
    assert len(stored) == json.loads((FIRST / "header.json").read_text())["examples"]["sft"]
    out = {name: copied(tok, rows, len(rows)) for name, rows in (("relabeled", relabeled), ("stored_answers", stored))}
    COPIED.write_text(json.dumps(out, indent=1) + "\n")
    print(out)


# ------------------------------------------------------------------------------------------ proposal test
def proposals() -> dict:
    """Shares per group with 95% intervals from the resampling of the proposal test: in every setting over the searches."""
    import eval_searches  # noqa: F401  (loads the package of the working folder before proposal_test.py)
    from proposal_test import interval
    names = {BASE: "gemma-4-12b", OURS: "evoim12b"}
    rows = {n: lines(RESULTS / f"proposal_test/{f}.jsonl") for n, f in names.items()}
    out = {"requests": len({(r["setting"], r["seed"], r["call"]) for r in rows[BASE]}), "answers": len(rows[OURS]),
           "settings": len({r["setting"] for r in rows[OURS]}), "draws": len({r["draw"] for r in rows[OURS]}), "groups": {}, "by_setting": {}}
    assert len(rows[BASE]) == len(rows[OURS]) == out["requests"] * out["draws"]
    for g in [*GROUPS, "all"]:
        part = {n: [r for r in v if g in ("all", group(r["setting"]))] for n, v in rows.items()}
        shares, limits, ratio = resampled(part)
        code = {names[n]: v for n, v in part.items()}
        for level, limits_ in ((0.90, resampled(part, level=0.90)[2]), (LEVEL, ratio)):      # 0.90: the interval that decides the test
            assert np.allclose(limits_, interval(code, names[OURS], lambda r: r["seed"], level=level)), "not the interval of the proposal test"
        out["groups"][g] = {"settings": len({r["setting"] for r in part[OURS]}), "answers": len(part[OURS]), "large": shares, "limits": limits,
                            "ratio": shares[OURS] / shares[BASE], "ratio_limits": ratio,
                            "ratio_limits_prompt": interval(code, names[OURS], lambda r: r["prompt_hash"], level=LEVEL),
                            "valid": {n: mean(r["valid"] for r in v) for n, v in part.items()}}
    for s in dict.fromkeys(r["setting"] for r in rows[OURS]):
        out["by_setting"][s] = {n: (mean(r["large_gain"] for r in v if r["setting"] == s), mean(r["valid"] for r in v if r["setting"] == s)) for n, v in rows.items()}
    return out


def mean(values) -> float:
    values = list(values)
    return sum(values) / len(values)


def resampled(part: dict, samples: int = 20000, seed: int = 1, level: float = LEVEL) -> tuple[dict, dict, tuple]:
    """The draws of proposal_test.interval, kept for each model as well as for the ratio."""
    rng, sums, q = np.random.default_rng(seed), np.zeros((samples, 4)), ((1 - level) / 2, (1 + level) / 2)
    arms = (OURS, BASE)
    for s in sorted({r["setting"] for r in part[OURS]}):
        table = np.array([[sum(r["large_gain"] for r in part[a] if (r["setting"], r["seed"]) == (s, k)) for a in arms]
                          + [sum((r["setting"], r["seed"]) == (s, k) for r in part[a]) for a in arms]
                          for k in sorted({r["seed"] for r in part[OURS] if r["setting"] == s})], float)
        sums += rng.multinomial(len(table), np.full(len(table), 1 / len(table)), samples) @ table
    share = {a: sums[:, i] / sums[:, 2 + i] for i, a in enumerate(arms)}
    return ({a: mean(r["large_gain"] for r in part[a]) for a in arms}, {a: tuple(np.quantile(share[a], q)) for a in arms},
            tuple(float(x) for x in np.quantile(share[OURS] / share[BASE], q)))


# ------------------------------------------------------------------------------------------ searches
def searches() -> dict:
    from eval_searches import HELD_OUT, SEEDS, calls_to, judge, paired, stored
    from scipy.stats import wilcoxon
    base, ours, plain = stored("base"), stored("evoim12b"), stored("variant_stored")
    assert len(base) == len(ours) == len(HELD_OUT) * len(SEEDS)
    of = lambda runs, s: [runs[s, k] for k in SEEDS]  # noqa: E731
    trivial = paired(base, ours)["trivial_settings"].split()
    settings = {}
    for s in HELD_OUT:
        b, o = of(base, s), of(ours, s)
        reference = median(r["best_400"] for r in b)
        assert [r["initial_cost"] for r in b] == [r["initial_cost"] for r in o], "the two models start from different initial rules"
        calls = {BASE: [calls_to(r["_by_call"], 1.02 * reference, FULL + 1) for r in b],
                 OURS: [calls_to([c for c in r["_by_call"] if c[0] <= BUDGET], 1.02 * reference, inf) for r in o]}
        row = {"group": group(s), "initial": median(r["initial_cost"] for r in b), "base_400": reference, "calls": calls, "trivial": s in trivial,
               "failed": {n: sum(r["failed_100"] for r in v) for n, v in ((BASE, b), (OURS, o))}, "curve": {}, "seeds": {}}
        for k in (10, 30, 100):
            row[k] = {n: median(r[f"best_{k}"] for r in v) for n, v in ((BASE, b), (OURS, o))}
            row[f"change_{k}"] = 100 * (row[k][OURS] / row[k][BASE] - 1)
        row["change_to_400"] = 100 * (row[100][OURS] / reference - 1)
        for n, v in ((BASE, b), (OURS, o)):
            row["seeds"][n] = [r["best_100"] for r in v]
            row["curve"][n] = [median(min([r["initial_cost"]] + [c for i, c in r["_by_call"] if i <= k]) for r in v) / reference for k in range(BUDGET + 1)]
            assert abs(row["curve"][n][-1] * reference / row[100][n] - 1) < 1e-12
        settings[s] = row
    test = lambda values: float(wilcoxon([log(1 + v / 100) for v in values]).pvalue)  # noqa: E731

    def summary(names: list) -> dict:
        v = [settings[s]["change_100"] for s in names]
        flat = lambda n: [c for s in names for c in settings[s]["calls"][n]]  # noqa: E731
        return {"settings": len(names), "median": median(v), "low": min(v), "high": max(v), "lower_any": sum(x < 0 for x in v), "higher_any": sum(x > 0 for x in v),
                "lower": sum(x < -EQUAL for x in v), "equal": sum(abs(x) <= EQUAL for x in v), "higher": sum(x > EQUAL for x in v),
                "calls": {n: median(flat(n)) for n in (BASE, OURS)}, "reached": {n: sum(c <= BUDGET for c in flat(n)) for n in (BASE, OURS)},
                "failed": {n: sum(settings[s]["failed"][n] for s in names) for n in (BASE, OURS)}}
    out = {"settings": settings, "trivial": trivial, "seeds": len(SEEDS), "runs": len(ours),
           "groups": {g: summary([s for s in settings if g in ("all", settings[s]["group"])]) for g in [*GROUPS, "all"]},
           "hard": summary([s for s in settings if s not in trivial]),
           "p": test([r["change_100"] for r in settings.values()]), "p_30": test([r["change_30"] for r in settings.values()]),
           "median_30": median(r["change_30"] for r in settings.values()), "lower_30": sum(r["change_30"] < 0 for r in settings.values()),
           "median_10": median(r["change_10"] for r in settings.values()),
           "median_to_400": median(r["change_to_400"] for r in settings.values()), "lower_to_400": sum(r["change_to_400"] < 0 for r in settings.values())}
    check, whole = paired(base, ours), judge(base, ours)      # the numbers of the evaluation script
    a = out["groups"]["all"]
    assert abs(check["median_change_percent"] - a["median"]) < 1e-9 and abs(check["wilcoxon_p"] - out["p"]) < 1e-12
    assert (check["settings_lower"], check["settings_higher"]) == (a["lower_any"], a["higher_any"])
    assert (whole["base_median_calls"], whole["median_calls"], whole["base_failed"], whole["failed"]) == (a["calls"][BASE], a["calls"][OURS], a["failed"][BASE], a["failed"][OURS])
    assert (check["base_median_calls_without_trivial"], check["median_calls_without_trivial"]) == (out["hard"]["calls"][BASE], out["hard"]["calls"][OURS])

    shared = {k for k in plain}                              # the variant without relabeling and EvoIM-12B on the same searches
    names = [s for s in HELD_OUT if (s, 1) in shared]
    assert shared == {(s, k) for s in names for k in SEEDS}
    x, y = paired(base, plain), paired(base, {k: v for k, v in ours.items() if k in shared})
    direct = [100 * (settings[s][100][OURS] / median(r["best_100"] for r in of(plain, s)) - 1) for s in names]
    out["plain"] = {"runs": len(plain), "settings": len(names), "variant": x, "ours": y, "failed": sum(r["failed_100"] for r in plain.values()),
                    "change": {s: 100 * c for s, c in x["_change"].items()}, "direct": median(direct), "direct_p": test(direct), "direct_lower": sum(d < 0 for d in direct)}
    return out


# ------------------------------------------------------------------------------------------ training
def training() -> dict:
    from evoim.finetune.split import TRAIN
    m, header, done = (json.loads(p.read_text()) for p in (DATA / "manifest_relabeled.json", RUN / "header.json", RUN / "done.json"))
    rows = lines(DATA / "sft_relabeled_train.jsonl")
    parts = {k: [r for r in rows if r["pools"] == [k]] for k in ("relabeled", "large_gain", "same_task")}
    assert sum(map(len, parts.values())) == len(rows) == header["examples"]["sft"] and len(m["settings"]) == len({r["setting"] for r in rows})
    loss = {r["step"]: r["val_nll_per_token"] for r in lines(RUN / "log.jsonl") if "val_nll_per_token" in r}
    served = done["steps"] // header["config"]["epochs"]
    first = json.loads((FIRST / "header.json").read_text())
    r = parts["relabeled"]
    return {"first_settings": len(TRAIN), "settings": len(m["settings"]), "runs_all": m["runs"], "runs_validation": len(m["validation_runs"]), "runs": m["runs"] - len(m["validation_runs"]),
            "used": len({x for q in rows for x in (q["run_id"], q["target_run_id"])}), "rows": {k: len(v) for k, v in parts.items()}, "total": len(rows),
            "validation": header["data"]["sft_relabeled_val.jsonl"]["rows"], "config": header["config"], "steps": done["steps"], "served": served, "loss": loss,
            "copied": json.loads(COPIED.read_text()), "copied_sample": m["copied"], "first": first["config"], "first_rows": first["examples"]["sft"],
            "first_steps": json.loads((FIRST / "done.json").read_text())["steps"], "groups": {g: sum(group(q["setting"]) == g for q in rows) for g in GROUPS},
            "target_above_best": 100 * median(q["above_final_best"] for q in r), "target_below_parent": 100 * median(q["gain_on_best_shown"] for q in r),
            "limits": m["limits"], "structures": len({(q["setting"], q["structure"]) for q in r}), "other_search": sum(q["run_id"] != q["target_run_id"] for q in r)}


# ------------------------------------------------------------------------------------------ test episodes
def reported_rules(folder: Path, settings: dict) -> dict | None:
    """Costs of the rules reported after 100 calls on the test episodes, from final_at_budget.py; None before that evaluation."""
    table, summary = folder / f"final_at_{BUDGET}.csv", folder / f"final_at_{BUDGET}_summary.json"
    if not table.exists() and not summary.exists():
        return None
    assert table.exists() and summary.exists(), f"only one of {table.name} and {summary.name} is in {folder}"
    s = json.loads(summary.read_text())
    assert (s["budget"], s["stream"], s["episodes"], s["equal_percent"], s["rehearsal"]) == (BUDGET, "test", 10_000, EQUAL, False), "not the evaluation of the paper"
    rows = list(csv.DictReader(table.open()))
    names = [r["setting"] for r in rows]
    assert len(names) == len(set(names)) == 20 and set(names) == set(settings), "the two sources hold different settings"
    out = {}
    for r in rows:
        assert r["type"] == settings[r["setting"]]["group"]
        x = {k: {BASE: float(r[f"{k}_median_base"]), OURS: float(r[f"{k}_median_evoim12b"])} for k in ("test", "search", "search_best")}
        x |= {f"{k}_change": 100 * (x[k][OURS] / x[k][BASE] - 1) for k in ("test", "search", "search_best")}
        for n in (BASE, OURS):                               # the same searches: the lowest search costs agree
            assert abs(x["search_best"][n] / settings[r["setting"]][BUDGET][n] - 1) < 1e-9, r["setting"]
        out[r["setting"]] = x
    for k in ("test", "search"):                             # the summary belongs to the table
        m = s["measures"][k]
        for part, g in [(m, None), *((v, g) for g, v in m["types"].items())]:
            v = [x[f"{k}_change"] for n, x in out.items() if g in (None, settings[n]["group"])]
            assert (part["settings"], part["lower"], part["equal"], part["higher"]) == (len(v), sum(c < -EQUAL for c in v), sum(abs(c) <= EQUAL for c in v), sum(c > EQUAL for c in v))
            assert abs(part["median_change_percent"] - median(v)) < 1e-9
        assert m["searches_per_arm"] == 60 and set(m["types"]) == set(GROUPS)
    return {"settings": out, "test": s["measures"]["test"], "search": s["measures"]["search"]}


def load(inputs: Path = RESULTS) -> dict:
    d = {"training": training(), "proposals": proposals(), "searches": searches()}
    return {**d, "test": reported_rules(inputs, d["searches"]["settings"])}


# ------------------------------------------------------------------------------------------ output
def one(x: float) -> str:
    text = f"{abs(x):.1f}"
    return ("$-$" if x < 0 and float(text) else "") + text


def thousands(x) -> str:
    return f"{x:,}"


def calls(x: float, limit: int) -> str:
    return f"$>${limit}" if x > limit else f"{x:g}"


def count(n: int) -> str:
    """Numbers below ten as words, as in the text."""
    return "zero one two three four five six seven eight nine".split()[n] if n < 10 else str(n)


def p_value(p: float) -> str:
    """One digit, two from 0.01 (so that 0.046 does not become 0.05), never in exponential form."""
    return f"{p:.2f}" if p >= 0.1 else np.format_float_positional(float(f"{p:.{1 if p >= 0.01 else 0}e}"), trim="-")


def test_macros(d: dict) -> list:
    """Reported rules after 100 calls: costs on the test episodes (TestCost) and, for the same rules, on the search episodes (TestSearch)."""
    t = d["test"]
    out = ["Rules reported after 100 calls on the 10,000 test episodes (results/finetune/final_at_100.csv and final_at_100_summary.json; changes are EvoIM-12B relative to the base "
           "model, medians of the seeds by setting; equal means a change of at most 0.05 percent in size). TestCost: cost on the test episodes; TestSearch: search cost of the same rules"]
    for key, name in (("test", "TestCost"), ("search", "TestSearch")):
        for g, short in ((None, ""), ("structures", "Struct"), ("farms", "Farm"), ("roads", "Road")):
            m = t[key] if g is None else t[key]["types"][g]
            q = f"{key}, {g or 'all settings'}"
            out += [(f"{name}Change{short}", one(m["median_change_percent"]), f"{q}, median change with its sign, percent")]
            if g is None and m["median_change_percent"] < 0:
                out += [(f"{name}Saving", one(abs(m["median_change_percent"])), f"{q}, median change without its minus sign, percent")]
            out += [(f"{name}Change{short}Low", one(m["lowest_change_percent"]), f"{q}, largest decrease, percent"),
                    (f"{name}Change{short}High", one(m["highest_change_percent"]), f"{q}, smallest decrease or largest increase, percent"),
                    (f"{name}Lower{short}", count(m["lower"]), f"{q}, settings with lower cost"), (f"{name}Equal{short}", count(m["equal"]), f"{q}, settings with equal cost"),
                    (f"{name}Higher{short}", count(m["higher"]), f"{q}, settings with higher cost"), (f"{name}WilcoxonP{short}", p_value(m["wilcoxon_p"]), f"{q}, two-sided Wilcoxon signed-rank test")]
        if t[key]["higher"]:
            top = t[key]["highest_setting"]
            section = next(v for k, v in SECTIONS.items() if top.startswith(k)).removesuffix(", costs in millions")
            out += [(f"{name}Increase", one(t[key]["highest_change_percent"]), f"{key}, largest increase, percent: {top}"), (f"{name}IncreaseSetting", f"{section}, {label(top).lower()}", f"{top}, names as in tab_model_settings.tex")]
    return out


def macros(d: dict) -> list:
    t, p, s = d["training"], d["proposals"], d["searches"]
    a, hard, plain, cfg, m = s["groups"]["all"], s["hard"], s["plain"], t["config"], "manifest_relabeled.json"
    log_ = "training log"
    from evoim.envs.road_settings import EXPERT
    printed = re.findall(r"^\\hspace\{0.6em\}(\S+) &", (ROOT / "paper/supplement/tab_settings_roads.tex").read_text(), re.M)[2:]
    assert [v.split()[-1] if v != "No budget" else "None" for v in ROADS.values()] == printed, "the budgets differ from those of the settings table"
    out = ["Training data and training (data/finetune/manifest_relabeled.json; header.json, log.jsonl and done.json of the training run)",
           ("TrainSettings", t["settings"], f"{m}, settings"), ("TrainSearches", t["runs"], f"{m}, runs without validation_runs"),
           ("ValidSearches", t["runs_validation"], f"{m}, validation_runs"), ("AllSearches", t["runs_all"], f"{m}, runs, training and validation"),
           ("RowsRelabeled", thousands(t["rows"]["relabeled"]), "sft_relabeled_train.jsonl, pools = relabeled"), ("RowsLargeGain", t["rows"]["large_gain"], "sft_relabeled_train.jsonl, pools = large_gain"),
           ("RowsSameTask", t["rows"]["same_task"], "sft_relabeled_train.jsonl, pools = same_task"), ("RowsTrain", thousands(t["total"]), "header.json, examples.sft"),
           ("RowsValid", t["validation"], "header.json, data, validation rows"),
           ("ShareRelabeled", one(100 * t["rows"]["relabeled"] / t["total"]), "rows with pools = relabeled / all rows, percent"),
           ("RowsStructures", thousands(t["groups"]["structures"]), "sft_relabeled_train.jsonl, k-out-of-n"), ("RowsFarms", thousands(t["groups"]["farms"]), "sft_relabeled_train.jsonl, wind farms"),
           ("RowsRoads", t["groups"]["roads"], "sft_relabeled_train.jsonl, road networks"),
           ("CopiedRelabeled", one(100 * t["copied"]["relabeled"]["either_parent"]), "results/finetune/copied_share.json, relabeled, either_parent, percent"),
           ("CopiedStored", one(100 * t["copied"]["stored_answers"]["either_parent"]), "results/finetune/copied_share.json, stored_answers, either_parent, percent"),
           ("WeakParent", f"{100 * t['limits']['weak']:g}", f"{m}, limits.weak, percent"), ("StrongTarget", f"{100 * t['limits']['strong']:g}", f"{m}, limits.strong, percent"),
           ("LargeGain", f"{100 * t['limits']['large']:g}", f"{m}, limits.large, and GAIN of scripts/finetune/proposal_test.py, percent"),
           ("TargetAboveBest", one(t["target_above_best"]), "sft_relabeled_train.jsonl, relabeled, median of above_final_best, percent"),
           ("TargetBelowParent", one(t["target_below_parent"]), "sft_relabeled_train.jsonl, relabeled, median of gain_on_best_shown, percent"),
           ("Rank", cfg["rank"], "header.json, config.rank"), ("LearningRate", f"$2\\times10^{{-4}}$" if cfg["learning_rate"] == 2e-4 else 1 / 0, "header.json, config.learning_rate"),
           ("Epochs", cfg["epochs"], "header.json, config.epochs"), ("BatchSize", cfg["batch_size"], "header.json, config.batch_size"),
           ("Updates", t["steps"], "done.json, steps"), ("ServedUpdates", t["served"], "done.json, steps / epochs: the adapter in use is that of the first epoch"),
           ("LossStart", f"{t['loss'][0]:.3f}", f"{log_}, val_nll_per_token, step 0"), ("LossServed", f"{t['loss'][t['served']]:.3f}", f"{log_}, val_nll_per_token, step {t['served']}"),
           ("LossEnd", f"{t['loss'][t['steps']]:.3f}", f"{log_}, val_nll_per_token, step {t['steps']}"),
           f"Proposal test (rows of results/finetune/proposal_test; shares, and {100 * LEVEL:.0f}% intervals with the resampling of scripts/finetune/proposal_test.py)",
           ("TestSettings", p["settings"], "distinct settings"), ("TestRequests", thousands(p["requests"]), "distinct requests"), ("TestDraws", {2: "two"}[p["draws"]], "answers per request and model"),
           ("TestAnswers", thousands(p["answers"]), "answers per model"), ("TestLevel", f"{100 * LEVEL:.0f}", "level of the interval")]
    for g, name in (("all", ""), ("structures", "Struct"), ("farms", "Farm"), ("roads", "Road")):
        r, w = p["groups"][g], f"{'all settings' if g == 'all' else g}"
        out += [(f"LargeBase{name}", one(100 * r["large"][BASE]), f"large_gain, base model, {w}, percent"), (f"LargeOurs{name}", one(100 * r["large"][OURS]), f"large_gain, EvoIM-12B, {w}, percent"),
                (f"LargeRatio{name}", f"{r['ratio']:.2f}", f"ratio of the two shares, {w}"), (f"LargeRatio{name}CI", "[{:.2f}, {:.2f}]".format(*r["ratio_limits"]), f"{100 * LEVEL:.0f}% interval of the ratio, {w}"),
                (f"ValidBase{name}", one(100 * r["valid"][BASE]), f"valid, base model, {w}, percent"), (f"ValidOurs{name}", one(100 * r["valid"][OURS]), f"valid, EvoIM-12B, {w}, percent")]
    signed = lambda x: one(abs(x))  # noqa: E731
    q = "eval_paired.csv, EvoIM-12B"
    out += ["Searches on the held-out settings (results/finetune/eval_runs.csv, eval_summary.csv, eval_paired.csv; changes are EvoIM-12B relative to the base model, medians of the seeds by setting)",
            ("HeldOut", a["settings"], f"{q}, settings"), ("Searches", s["runs"], f"{q}, searches"), ("Calls", BUDGET, "calls per search"), ("Seeds", {3: "three"}[s["seeds"]], "seeds per setting"),
            ("Saving", signed(a["median"]), f"{q}, median_change_percent without its minus sign"),
            ("SettingsEqual", {3: "three"}[a["equal"]], "settings with a change of at most 0.05 percent in size, the limit of equal costs in numbers_settings.tex"),
            ("SettingsClearlyLower", a["lower"], "settings with a decrease of more than 0.05 percent"),
            ("SettingsClearlyHigher", {1: "one"}[a["higher"]], "settings with an increase of more than 0.05 percent"),
            ("SettingsLower", a["lower"], f"same as SettingsClearlyLower; {a['lower_any']} without the limit ({q}, settings_lower)"),
            ("SettingsHigher", {1: "one"}[a["higher"]], f"same as SettingsClearlyHigher; {count(a['higher_any'])} without the limit ({q}, settings_higher)"), ("WilcoxonP", f"{s['p']:.1g}", f"{q}, wilcoxon_p, two-sided")]
    assert a["median"] < 0
    for g, name in (("structures", "Struct"), ("farms", "Farm"), ("roads", "Road")):
        r = s["groups"][g]
        out += [(f"Change{name}Median", one(r["median"]), f"best_100, median change, {g}, percent"), (f"Change{name}Low", one(r["low"]), f"best_100, largest decrease, {g}, percent"),
                (f"Change{name}High", one(r["high"]), f"best_100, smallest decrease or largest increase, {g}, percent"), (f"Lower{name}", r["lower"], f"{g}: settings with a decrease of more than 0.05 percent"),
                (f"Settings{name}", r["settings"], f"{g}: held-out settings")]
    top = max(s["settings"], key=lambda k: s["settings"][k]["change_100"])
    assert top == "Cologne-v1-moderate-budget"
    out += [("Increase", one(s["settings"][top]["change_100"]), f"best_100, largest increase, percent: {top}"), ("IncreaseBudget", ROADS[top].split()[-1], f"budget in millions of {top}, a row of tab_settings_roads.tex"),
            ("IncreaseSegments", EXPERT[top][0], "evoim/envs/road_settings.py, EXPERT, segments"),
            ("ReachBase", f"{a['calls'][BASE]:g}", "eval_summary.csv, base_median_calls"), ("ReachOurs", f"{a['calls'][OURS]:g}", "eval_summary.csv, median_calls"),
            ("ReachBaseHard", f"{hard['calls'][BASE]:g}", "eval_paired.csv, base_median_calls_without_trivial"), ("ReachOursHard", f"{hard['calls'][OURS]:g}", "eval_paired.csv, median_calls_without_trivial"),
            ("TrivialSettings", {4: "four"}[len(s["trivial"])], "eval_paired.csv, trivial_settings"), ("TargetMargin", 2, "target: 1.02 x median best_400 of the base model, percent"),
            ("ReachedBase", a["reached"][BASE], "base searches at the target within 100 calls, of 60"), ("ReachedOurs", a["reached"][OURS], "EvoIM-12B searches at the target within 100 calls, of 60"),
            ("FailedBase", a["failed"][BASE], "eval_summary.csv, base_failed"), ("FailedOurs", a["failed"][OURS], "eval_summary.csv, failed"),
            ("FailedBaseHard", hard["failed"][BASE], "failed searches of the base model without the four settings of TrivialSettings, of 48"),
            ("FailedOursHard", hard["failed"][OURS], "failed searches of EvoIM-12B without the four settings of TrivialSettings, of 48"),
            ("SavingThirty", signed(s["median_30"]), "best_30, median change without its minus sign, percent"), ("LowerThirty", s["lower_30"], "best_30, settings with lower cost"),
            ("WilcoxonPThirty", f"{s['p_30']:.1g}", "best_30, two-sided Wilcoxon test"),
            ("ToFull", one(s["median_to_400"]), "best_100 of EvoIM-12B against best_400 of the base model, median change, percent"),
            ("LowerToFull", s["lower_to_400"], "settings where EvoIM-12B after 100 calls costs less than the base model after 400"),
            "Variant trained on the stored answers without relabeling, on the settings where it has finished searches (eval_paired.csv), and EvoIM-12B on the same settings",
            ("PlainSettings", plain["settings"], "settings"), ("PlainSearches", plain["runs"], "searches"), ("PlainRows", thousands(t["first_rows"]), "header.json of its training run, examples.sft"),
            ("PlainEpochs", {1: "one"}[t["first"]["epochs"]], "header.json, config.epochs"), ("PlainLearningRate", "$1\\times10^{-4}$" if t["first"]["learning_rate"] == 1e-4 else 1 / 0, "header.json, config.learning_rate"),
            ("PlainUpdates", t["first_steps"], "done.json, steps")]
    v, y = plain["variant"], plain["ours"]
    assert v["median_change_percent"] < 0 and y["median_change_percent"] < 0
    out += [("PlainSaving", signed(v["median_change_percent"]), "median_change_percent without its minus sign"), ("PlainWilcoxonP", f"{v['wilcoxon_p']:.2f}", "wilcoxon_p"),
            ("PlainLower", v["settings_lower"], "settings_lower"), ("PlainHigher", {5: "five"}[v["settings_higher"]], "settings_higher"),
            ("SameSaving", signed(y["median_change_percent"]), "EvoIM-12B on the same settings, median change without its minus sign"), ("SameWilcoxonP", f"{y['wilcoxon_p']:.1g}", "EvoIM-12B on the same settings"),
            ("SameLower", y["settings_lower"], "EvoIM-12B on the same settings"), ("SameHigher", {2: "two"}[y["settings_higher"]], "EvoIM-12B on the same settings"),
            ("DirectSaving", signed(plain["direct"]), "EvoIM-12B against the variant, median change by setting without its minus sign, percent"),
            ("DirectWilcoxonP", f"{plain['direct_p']:.1g}", "EvoIM-12B against the variant"), ("DirectLower", plain["direct_lower"], "settings where EvoIM-12B costs less than the variant")]
    assert plain["direct"] < 0
    return out + (test_macros(d) if d["test"] else [])


def write_macros(d: dict, paper: Path) -> list:
    text, pairs = ["% Generated by scripts/finetune/paper_numbers.py; do not edit.", "% Names and values of the model EvoIM-12B; paths are relative to the project folder."], []
    taken = set(re.findall(r"\\newcommand\{\\(\w+)\}", "".join((ROOT / "paper" / f).read_text() for f in ("numbers.tex", "numbers_settings.tex") if (ROOT / "paper" / f).exists())))
    for m in macros(d):
        if isinstance(m, str):
            text += ["", f"% --- {m}"]
            continue
        name = "Model" + m[0]
        assert name not in taken and name.isalpha(), name
        taken.add(name)
        pairs.append((name, str(m[1]), m[2]))
        text.append(f"\\newcommand{{\\{name}}}{{{m[1]}}} % {m[2]}")
    (paper / "numbers_model.tex").write_text("\n".join(text) + "\n")
    return pairs


HEAD = "% Generated by scripts/finetune/paper_numbers.py; do not edit.\n"


def note(text: str) -> str:
    return "\n\\vspace{4pt}\n\\noindent\\begin{minipage}{\\textwidth}\n\\textit{\\textbf{Note:} " + text + "}\n\\end{minipage}\n"


def bold(pair: list, best: int | None) -> list:
    return [f"\\textbf{{{x}}}" if i == best else x for i, x in enumerate(pair)]


def main_table(d: dict) -> str:
    p, s, test = d["proposals"]["groups"], d["searches"]["groups"], d["test"]
    body = []
    for g, name in [*GROUPS.items(), ("all", "All")]:
        r, large = s[g], p[g]["large"]
        reach = [r["calls"][BASE], r["calls"][OURS]]
        cells = [name, str(r["settings"]), *bold([one(100 * large[n]) for n in (BASE, OURS)], int(large[OURS] > large[BASE])), one(r["median"]),
                 *([one((test["test"] if g == "all" else test["test"]["types"][g])["median_change_percent"])] if test else []), f"{one(r['low'])} to {one(r['high'])}",
                 str(r["lower"]), *bold([calls(reach[0], FULL), calls(reach[1], BUDGET)], None if reach[0] == reach[1] else int(reach[1] < reach[0]))]
        body += ["\\midrule"] * (g == "all") + [" & ".join(cells) + " \\\\"]
    return HEAD + r"""\begin{table}[tbp]
\centering
\caption{Gemma 4 12B and EvoIM-12B on the held-out settings. Bold marks the better value of each pair}
\label{tab:model}
\setlength{\tabcolsep}{0pt}
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}""" + ("lrrrrrrrrr" if test else "lrrrrrrrr") + r"""@{}}
\toprule
 & & \multicolumn{2}{c}{Large gains (\%)} & """ + (r"""\multicolumn{4}{c}{Cost after 100 calls} & \multicolumn{2}{c}{Calls to target} \\
\cmidrule{3-4}\cmidrule{5-8}\cmidrule{9-10}
System & Settings & Gemma & EvoIM & Change (\%) & Test (\%) & Range (\%) & Lower & Gemma & EvoIM \\""" if test else r"""\multicolumn{3}{c}{Cost after 100 calls} & \multicolumn{2}{c}{Calls to target} \\
\cmidrule{3-4}\cmidrule{5-7}\cmidrule{8-9}
System & Settings & Gemma & EvoIM & Change (\%) & Range (\%) & Lower & Gemma & EvoIM \\""") + r"""
\midrule
""" + "\n".join(body) + "\n\\bottomrule\n\\end{tabular*}\n" + note(
        "Large gains is the share of proposals that are valid and more than 5\\% cheaper than the best rule shown in the request; for road networks it covers the four settings of the network with 60 segments. "
        + ("Change is the median over the settings of the lowest search cost with EvoIM-12B relative to that with Gemma 4 12B, with its range over the settings, and Lower is the number of "
           f"settings in which this cost is lower by more than {EQUAL}\\%. Test is the median change in the cost of the reported rules on 10,000 test episodes. " if test else
           "Change is the median over the settings of the cost with EvoIM-12B relative to that with Gemma 4 12B, and Lower is the number of settings in which the cost is lower by more than "
           f"{EQUAL}\\%. ") +
        "Calls to target is the median number of calls until a search comes within 2\\% of the median cost of Gemma 4 12B after 400 calls.") + "\\end{table}\n"


SECTIONS = {"struct_uc": "$k$-out-of-$n$, independent", "struct_c": "$k$-out-of-$n$, correlated", "owf": "Wind farm", "Cologne-v1": "Cologne, 60 segments, costs in millions",
            "CologneBonn": "Cologne, Bonn, and D\\\"usseldorf, 178 segments, costs in millions"}
ROADS = {"Cologne-v1-critical-budget": "Budget 150", "Cologne-v1": "Budget 200", "Cologne-v1-moderate-budget": "Budget 300", "Cologne-v1-unconstrained": "No budget",
         "CologneBonnDusseldorf-v1": "Budget 800", "CologneBonnDusseldorf-v1-unconstrained": "No budget"}


def label(s: str) -> str:
    if s in ROADS:
        return ROADS[s]
    size = {"50": "48-out-of-50", "100": "95-out-of-100"}[re.findall(r"\d+", s)[0]] if s.startswith("struct") else re.findall(r"\d+", s)[0] + " turbines"
    return size + (", campaign price" if s.endswith("_cc") else ", per-level" if s.endswith("per_level") else "")


def settings_table(d: dict) -> str:
    rows, test = d["searches"]["settings"], d["test"]
    width = 10 if test else 9                                # with the test costs, fewer digits and pairs in one column keep the width of the page
    body = []
    for key, title in SECTIONS.items():
        names = [s for s in rows if s.startswith(key) and not (key == "Cologne-v1" and "Bonn" in s)]
        names = sorted(names, key=list(ROADS).index) if key.startswith("Cologne") else names
        body.append(f"\\multicolumn{{{width}}}{{@{{}}l}}{{\\textit{{{title}}}}} \\\\")
        for s in names:
            r, unit = rows[s], 1e6 if s in ROADS else 1
            digits = {"structures": 2, "farms": 1, "roads": 0}[r["group"]] if test else 1 if s in ROADS else 2
            pair = [r[100][BASE], r[100][OURS]]
            shown = lambda pair: [f"{x / unit:,.{digits}f}" for x in pair]  # noqa: B023, E731
            better = lambda pair: bold(shown(pair), None if len(set(shown(pair))) == 1 else int(pair[1] < pair[0]))  # noqa: B023, E731
            tested = [test["settings"][s]["test"][n] for n in (BASE, OURS)] if test else None
            reach = [median(r["calls"][BASE]), median(r["calls"][OURS])]
            last = [calls(reach[0], FULL), calls(reach[1], BUDGET), str(r["failed"][BASE]), str(r["failed"][OURS])]
            last = [f"{last[0]} / {last[1]}", f"{last[2]} / {last[3]}"] if test else last
            mark = "$^{a}$" if r["trivial"] else ""
            body.append(" & ".join(["\\hspace{0.6em}" + label(s) + mark, f"{r['base_400'] / unit:,.{digits}f}", *better(pair),
                                    one(r["change_100"]), *([*better(tested), one(test["settings"][s]["test_change"])] if test else []), *last]) + " \\\\")
    return HEAD + r"""\begin{table}[tbp]
\centering
\caption{Searches with Gemma 4 12B and EvoIM-12B in the 20 held-out settings. Bold marks the lower cost after 100 calls}
\label{tab:model_settings}
\setlength{\tabcolsep}{0pt}\renewcommand{\arraystretch}{0.975}
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}""" + "l" + "r" * (width - 1) + r"""@{}}
\toprule
""" + (r""" & Gemma, & \multicolumn{3}{c}{Search cost, 100 calls} & \multicolumn{3}{c}{Test cost, 100 calls} & Calls to & \\
\cmidrule{3-5}\cmidrule{6-8}
System & 400 calls & Gemma & EvoIM & (\%) & Gemma & EvoIM & (\%) & target & Failed \\""" if test else r""" & Gemma, & \multicolumn{3}{c}{Cost after 100 calls} & \multicolumn{2}{c}{Calls to target} & \multicolumn{2}{c}{Failed} \\
\cmidrule{3-5}\cmidrule{6-7}\cmidrule{8-9}
System & 400 calls & Gemma & EvoIM & (\%) & Gemma & EvoIM & Gemma & EvoIM \\""") + r"""
\midrule
""" + "\n".join(body) + "\n\\bottomrule\n\\end{tabular*}\n" + note(
        "Costs and calls are medians over three searches. " + ("The cost after 400 calls and the search cost are the lowest of a search on the episodes that rank its rules. The test cost is that of the "
        "reported rules on 10,000 test episodes, as in Tables~\\ref{tab:results_marl} and~\\ref{tab:results_roads}. " if test else "Costs are the lowest of a search on the episodes that rank its rules, whereas Tables~\\ref{tab:results_marl} and~\\ref{tab:results_roads} "
        "give the costs of the reported rules on test episodes. ") + "The target is a " + ("search " if test else "") + "cost within 2\\% of the median cost of Gemma 4 12B after 400 calls. "
        "Failed counts the searches whose reported rule after 100 calls is less than 2\\% cheaper than the better tuned initial rule. " + ("The last two columns give Gemma 4 12B / EvoIM-12B. " if test else "") +
        "$^{a}$The better tuned initial rule already meets the target.") + "\\end{table}\n"


def training_table(d: dict) -> str:
    t = d["training"]
    c, f = t["config"], t["first"]
    rate = {2e-4: r"$2\times10^{-4}$", 1e-4: r"$1\times10^{-4}$"}
    assert c["rank"] == f["rank"] and c["batch_size"] == f["batch_size"] and c["alpha"] == f["alpha"]
    rows = [r"\multicolumn{3}{@{}l}{\textit{Training data}}", ("Benchmark settings", t["settings"], t["first_settings"]), ("Relabeled requests", thousands(t["rows"]["relabeled"]), "--"),
            ("Stored answers with a large gain", t["rows"]["large_gain"], "--"), ("Best stored answers to the same task", t["rows"]["same_task"], "--"),
            ("Stored answers that improve a rule", "--", thousands(t["first_rows"])), ("Training examples", thousands(t["total"]), thousands(t["first_rows"])),
            ("Tokens copied from a shown rule (\\%)", one(100 * t["copied"]["relabeled"]["either_parent"]), one(100 * t["copied"]["stored_answers"]["either_parent"])),
            r"\multicolumn{3}{@{}l}{\textit{Training}}", ("Rank of the adapter", c["rank"], f["rank"]), ("Learning rate", rate[c["learning_rate"]], rate[f["learning_rate"]]),
            ("Batch size", c["batch_size"], f["batch_size"]), ("Epochs", c["epochs"], f["epochs"]), ("Updates", t["steps"], t["first_steps"]), ("Updates of the adapter in use", t["served"], t["first_steps"])]
    body = "\n".join((r if isinstance(r, str) else "\\hspace{0.6em}" + " & ".join(map(str, r))) + " \\\\" for r in rows)
    return HEAD + r"""\begin{table}[tbp]
\centering
\caption{Training data and hyperparameters of EvoIM-12B and of the variant without relabeling}
\label{tab:model_training}
\begin{tabular}{@{}l@{\hspace{24pt}}r@{\hspace{24pt}}r@{}}
\toprule
Quantity & EvoIM-12B & Without relabeling \\
\midrule
""" + body + "\n\\bottomrule\n\\end{tabular}\n" + note(
        "The share of copied tokens of EvoIM-12B refers to the relabeled requests. It counts the tokens of an answer that also stand in a rule shown in the request, in sequences of at least four tokens.") + "\\end{table}\n"


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--copied", action="store_true")
    p.add_argument("--inputs", type=Path, default=RESULTS, help="folder of final_at_100.csv and final_at_100_summary.json")
    p.add_argument("--out", type=Path, default=ROOT / "paper", help="folder in the place of paper/")
    args = p.parse_args()
    if args.copied:
        return copied_share()
    d, paper = load(args.inputs), args.out
    for folder in ("tables", "supplement"):
        (paper / folder).mkdir(parents=True, exist_ok=True)
    for name, value, source in write_macros(d, paper):
        print(f"{name} = {value}   % {source}")
    (paper / "tables/tab_model.tex").write_text(main_table(d))
    (paper / "supplement/tab_model_settings.tex").write_text(settings_table(d))
    (paper / "supplement/tab_model_training.tex").write_text(training_table(d))
    if d["test"] is None:
        print(f"\nno test costs: {args.inputs / 'final_at_100.csv'} does not exist yet")
    elif d["test"]["test"]["median_change_percent"] >= 0:
        print("\nWARNING: the median change of the test cost is not negative; \\ModelTestCostSaving is not defined")
    return d


if __name__ == "__main__":
    main()
