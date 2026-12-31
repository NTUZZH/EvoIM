"""Scores the rules of a finished search on the 50 test systems (score stream, episodes 0 to 1,999) and on benchmark settings.

    python scripts/population/score.py RUN_FOLDER [--steps best short pruned own] [--calls 100]

Steps, each stored once in results/population/scores/<run>.json:
  best    the rule with the lowest population objective (tuned again with the full budget when the search used a smaller one)
  short   the rule with the lowest complexity within 1% of it
  pruned  the best rule without the parts that change the population objective by less than 0.1%, tuned again
  own     the best rule with constants tuned for every test system alone (reference of the transfer loss)
``--calls`` uses only the first calls of a run; the result gets the suffix ``@calls``.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from setup import OUT, RUNS, load_program, options, population_constants, systems  # isort: skip
import prune

from evoim.archive import Program, reported_rule
from evoim.evaluator import evaluate
from evoim.loop import read_calls
from evoim.population import search
from evoim.population.envs import System
from evoim.population.tuning import tune_population
from evoim.tuner import tune

FRESH, BENCH = 1_000_000, 2_000_000                     # search episodes of the choice of own constants; score episodes of the benchmark
BENCHMARK = [System("struct_uc_10", "struct_uc", 10, 9, False), System("struct_uc_50", "struct_uc", 50, 48, False),
             System("owf_1", "owf", 2, 0, False), System("owf_5", "owf", 10, 0, False)]


def candidates(folder, calls=None):
    """Distinct scored rules of a run, tuned constants inserted."""
    out = []
    for r in read_calls(folder):
        if calls and r["iteration"] > calls:
            continue
        if r["valid"] and r["stage3_cost"] is not None and not r["duplicate_of"]:
            text = load_program(r["program_text"]).render(r["constants_after"])
            out.append(Program(r["program_id"], text, r["constants_after"], r["score"], r["stage3_cost"], r["stage3_se"] or 0.0,
                               r["complexity"], 0.0, order=len(out)))
    return out


def objective(t, text):
    return t.population.evaluate(load_program(text), None, 2000, "search", 200).mean


def retune(t, text, seed):
    """Full budget from the constants in the text; the result is never worse than the start on the final episodes."""
    program = load_program(text)
    if not program.params:
        return text, objective(t, text)
    r = tune_population(program, t.population, [program.clean_constants()], starts_count=2, evaluations=450, episodes=200, seed=seed,
                        final_episodes=2000)
    return program.render(r.constants), r.cost


def dead_constants(t, text):
    program, dead = load_program(text), []
    base = [evaluate(program, None, e, 1000, "score").cost for e in t.envs]
    for name, p in program.params.items():
        same = True
        for value in (p.low, p.high):
            c = {**program.clean_constants(), name: value}
            same = same and all(np.allclose(evaluate(program, c, e, 1000, "score").cost, b, rtol=1e-12) for e, b in zip(t.envs, base))
        dead += [name] * same
    return dead


def measure(t, text, name):
    program = load_program(text)
    out = dict(id=name, text=program.render(), objective=objective(t, text), complexity=program.complexity, lines=program.logic_lines,
               constants=len(program.params), fields=sorted(program.asset_fields | program.system_fields), dead=dead_constants(t, text),
               test={}, train={}, benchmark={})
    for group in ("test", "train"):
        for s in systems(group):
            r = evaluate(program, None, search.make_env(s), 2000, "score")
            out[group][s.name] = dict(cost=r.mean, se=r.se, parts=r.parts)
    for s in BENCHMARK:
        r = evaluate(program, None, search.make_env(s), 10_000, "score", BENCH)
        out["benchmark"][s.name + ("_per_level" if s.family == "owf" else "")] = dict(cost=r.mean, se=r.se)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("run")
    p.add_argument("--steps", nargs="+", default=["best", "short", "pruned", "own"])
    p.add_argument("--calls", type=int)
    a = p.parse_args()
    folder = Path(a.run) if Path(a.run).is_absolute() else RUNS / a.run
    label = folder.name + (f"@{a.calls}" if a.calls else "")
    path = OUT / "scores" / f"{label}.json"
    path.parent.mkdir(exist_ok=True)
    done = json.loads(path.read_text()) if path.exists() else {"run": label}

    def store(key, value):
        done[key] = value
        path.write_text(json.dumps(done, indent=1) + "\n")
        print(label, key, flush=True)

    t = search.training(options("cost"))
    spec = json.loads((folder / "run.json").read_text())["config"]["evaluation"]
    small = spec.get("starts", 2) * spec.get("evaluations", 450) < 900
    seed = json.loads((folder / "run.json").read_text())["search_seed"]
    found = candidates(folder, a.calls)
    best = min(found, key=lambda x: (x.cost, x.complexity))
    if "best" in a.steps and "best" not in done:
        text = retune(t, best.text, 100 + seed)[0] if small else best.text
        store("best", {**measure(t, text, best.id), "search_objective": best.cost, "structures": len(found)})
    if "short" in a.steps and "short" not in done:
        rule = reported_rule(found)
        text = retune(t, rule.text, 100 + seed)[0] if small else rule.text
        store("short", {**measure(t, text, rule.id), "search_objective": rule.cost})
    if "pruned" in a.steps and "pruned" not in done:
        prune.evaluate = lambda q, c, env, episodes, stream, first: t.population.evaluate(q, c, episodes, stream, first)
        text = prune.prune(done["best"]["text"], None)
        text, _ = retune(t, text, 200 + seed)
        store("pruned", measure(t, text, best.id + " pruned"))
    if "own" in a.steps and "own" not in done:
        program, out = load_program(done["best"]["text"]), {}
        for s in systems("test"):
            env = search.make_env(s)
            given = program.clean_constants()
            tuned = tune(program, env, [given], starts_count=2, evaluations=450, episodes=200, seed=0, final_episodes=2000).constants
            chosen = min((given, tuned), key=lambda c: evaluate(program, c, env, 2000, "search", FRESH).mean)
            r = evaluate(program, chosen, env, 2000, "score")
            out[s.name] = dict(cost=r.mean, se=r.se, constants=chosen)
        store("own", out)


if __name__ == "__main__":
    main()
