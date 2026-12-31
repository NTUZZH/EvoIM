"""Which parts of the printed portable rule (seed 3, pruned) carry its saving on the 50 unseen systems?

    python scripts/population/knockout.py anchors          the pruned rule and the best hand-written rule must reproduce per_system.csv
    python scripts/population/knockout.py run NAME ...     removes a part, tunes the constants again, scores the variant
    python scripts/population/knockout.py report           results/population/knockout.csv and knockout.md

Tuning: ``score.retune`` with seed 203, the call that produced the pruned rule: 12 training systems, 2 starts x 450 candidates, 200 episodes of
the search stream, final comparison on 2,000 further episodes, start at the constants of the pruned rule. Scores: score stream, episodes 0 to
1,999, reference costs b and bootstrap over systems. Constants that are no longer read are removed before the tuning.
"""
import ast
import csv
import json
import os
import sys
import time

import numpy as np

from setup import OUT, PILOT, ROOT, RULES, load_program, options, population_constants, records, systems  # isort: skip
import prune
import score

from evoim.evaluator import evaluate
from evoim.population import search
from printed_rule import PRUNED

RUN = ROOT / "runs/knockout"
SEED = 200 + 3
VARIANTS = {  # name: (label, [(line of the pruned rule, line of the variant)])
    "control": ("None (all parts, tuned again)", []),
    "rank": ("1. Rank discount of simultaneous repairs", [("gain = g6 * np.exp(-rank * kn / np.maximum(system['tolerated'], 1))", "gain = g6")]),
    "level": ("2. Level-dependent repair hurdle", [("hurdle = (c['a'] + (1 - c['a']) * level) * assets['cost_repair']", "hurdle = c['a'] * assets['cost_repair']")]),
    "shared": ("3. Shared-risk term", [("net = gain - hurdle - c['w'] * assets['shared_risk']", "net = gain - hurdle")]),
    "wait": ("4. Credit for the risk of waiting", [("value = assets['inspection_value_6'] + 0.5 * assets['risk_wait_6']", "value = assets['inspection_value_6']")]),
    "gate": ("5. Campaign gate", [("inspect = (value > share * price) & ~repair & worth", "inspect = (value > share * price) & ~repair")]),
    "share": ("6. Lower inspection hurdle with a campaign", [("share = 1 - 0.5 * system['campaign_cost']", "share = 1")]),
    "size": ("7. Size factor", [("size = system['n'] / (system['n'] + 2)", "size = 1")]),
}
test = systems("test")
names = [s.name for s in test]
applied = {r["system"]: r["rules"] for r in records(PILOT / "applied.jsonl")}
b = np.array([min(v[k] for v in applied[n].values() for k in ("own", "transfer")) for n in names])
draws = np.random.default_rng(1).integers(0, len(names), (10_000, len(names)))
farm = np.array([s.family == "owf" for s in test])
campaign = np.array([s.campaign for s in test])
GROUPS = {"all": farm | ~farm, "k-out-of-n": ~farm, "wind farm": farm, "campaign price": campaign, "no campaign price": ~campaign}
PARTS = ("inspection", "repair", "risk", "campaign")


def variant(name):
    text = PRUNED.read_text()
    for old, new in [("    repair = repair\n", "")] + VARIANTS[name][1]:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    return load_program(ast.unparse(prune.clean(ast.parse(text)))).render()


def scores(program, constants=None):
    found = [evaluate(program, constants, search.make_env(s), 2000, "score") for s in test]
    return dict(cost=[r.mean for r in found], parts=[r.parts for r in found])


def store(name, value):
    RUN.mkdir(parents=True, exist_ok=True)
    (RUN / f"{name}.json").write_text(json.dumps(value, indent=1) + "\n")


def anchors():
    best = population_constants()["R-cb+cap"]["constants"]
    rows = list(csv.DictReader(open(OUT / "per_system.csv")))
    for name, program, constants, key in (("pruned", load_program(PRUNED.read_text()), None, ("cost units, Sonnet", "3", "pruned")),
                                          ("hand", load_program(RULES["R-cb+cap"]), best, ("R-cb+cap", "", "population constants"))):
        found = scores(program, constants)
        stored = {r["system"]: float(r["cost"]) for r in rows if (r["arm"], r["seed"], r["variant"]) == key}
        gap = max(abs(c / stored[n] - 1) for n, c in zip(names, found["cost"]))
        mean = float(np.mean(np.array(found["cost"]) / b))
        print(f"{name}: {mean:.4f}; largest relative difference to per_system.csv {gap:.1e}", flush=True)
        assert f"{mean:.4f}" == {"pruned": "1.0898", "hand": "1.1572"}[name] and gap < 1e-5, "anchor does not reproduce"
        store(name, dict(found, constants=constants or program.clean_constants()))


def run(name):
    text = variant(name)
    t, begin = search.training(options("cost")), time.time()
    start = score.objective(t, text)
    text, cost = score.retune(t, text, SEED)
    program = load_program(text)
    print(f"{name}: objective {start:.4f} -> {cost:.4f}, {program.clean_constants()}, {time.time() - begin:.0f} s elapsed", flush=True)
    store(name, dict(scores(program), text=text, constants=program.clean_constants(), objective=score.objective(t, text), untuned=start))


def interval(f):
    return np.quantile([f(d) for d in draws], (0.025, 0.975))


def report():
    t = search.training(options("cost"))
    data = {n: json.loads((RUN / f"{n}.json").read_text()) for n in ("pruned", "hand", *VARIANTS)}
    data["pruned"]["objective"] = score.objective(t, PRUNED.read_text())
    data["hand"]["objective"] = t.population.evaluate(load_program(RULES["R-cb+cap"]), data["hand"]["constants"], 2000, "search", 200).mean
    label = {"pruned": "Printed rule (pruned rule of seed 3)", "hand": "Best hand-written rule (cost-benefit rule, limited inspections)"} | {k: v[0] for k, v in VARIANTS.items()}
    base, rows = np.array(data["pruned"]["cost"]) / b, []
    for name in ("pruned", *VARIANTS, "hand"):
        d = data[name]
        x = np.array(d["cost"]) / b
        row = dict(variant=name, label=label[name], constants=" ".join(f"{k}={v:g}" for k, v in d["constants"].items()), objective=d["objective"], normalized=x.mean())
        row["low"], row["high"] = interval(lambda i: x[i].mean())
        for g, m in GROUPS.items():
            index = np.flatnonzero(m)
            sample = draws if g == "all" else index[np.random.default_rng(1).integers(0, index.size, (10_000, index.size))]
            ratio = x[sample].mean(1) / base[sample].mean(1) - 1
            low, high = np.quantile(ratio, (0.025, 0.975))
            row |= {f"normalized {g}": x[m].mean(), f"extra {g}": 100 * (x[m].mean() / base[m].mean() - 1), f"extra low {g}": 100 * low, f"extra high {g}": 100 * high}
        row["dearer on"], row["cheaper on"] = int((x > base * (1 + 1e-9)).sum()), int((x < base * (1 - 1e-9)).sum())
        row |= {p: np.mean([q.get(p, 0) / y for q, y in zip(d["parts"], b)]) for p in PARTS}
        rows.append(row)
    with open(OUT / "knockout.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows({k: f"{v:.6g}" if isinstance(v, float) else v for k, v in r.items()} for r in rows)

    def extra(r, g):
        return "0" if r["variant"] == "pruned" else f"{r[f'extra {g}']:.1f} [{r[f'extra low {g}']:.1f}, {r[f'extra high {g}']:.1f}]"
    lines = ["| Part removed | Constants after tuning | Training objective | Normalized cost, 50 unseen systems | Additional cost, % | k-out-of-n: cost; additional, % | Wind farm: cost; additional, % | Dearer, cheaper on |", "|" + "---|" * 8]
    lines += [f"| {r['label']} | {r['constants']} | {r['objective']:.4f} | {r['normalized']:.4f} [{r['low']:.3f}, {r['high']:.3f}] | {extra(r, 'all')} | {r['normalized k-out-of-n']:.3f}; {extra(r, 'k-out-of-n')} | "
              f"{r['normalized wind farm']:.3f}; {extra(r, 'wind farm')} | {r['dearer on']}, {r['cheaper on']} |" for r in rows]
    lines += ["", f"| Part removed | With campaign price ({campaign.sum()}): additional, % | Without ({(~campaign).sum()}): additional, % | Inspection | Repair | Risk | Campaign |", "|" + "---|" * 7]
    lines += [f"| {r['label']} | {extra(r, 'campaign price')} | {extra(r, 'no campaign price')} | " + " | ".join(f"{r[p]:.3f}" for p in PARTS) + " |" for r in rows]
    (RUN / "tables.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    command, *rest = sys.argv[1:]
    print(command, *rest, "pid", os.getpid(), flush=True)
    if command == "run":
        for n in rest:
            run(n)
    else:
        {"anchors": anchors, "report": report}[command]()
