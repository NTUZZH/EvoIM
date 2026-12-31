"""Study 2, first part: tunes the five fixed forms on every system outside the training ranges and scores own and population constants."""
import argparse
import json

import numpy as np

from setup import OUT, RULES, load_program, population_constants

from evoim.evaluator import evaluate
from evoim.population import search
from evoim.population.envs import read_systems, write_systems
from evoim.population.far import draw
from evoim.prompts.initial import NO_ACTION
from evoim.tuner import tune

FRESH = 1_000_000
p = argparse.ArgumentParser()
p.add_argument("--part", default="0/1")
a = p.parse_args()
i, m = map(int, a.part.split("/"))
folder = OUT / "far"
folder.mkdir(exist_ok=True)
if not (folder / "systems.csv").exists():
    write_systems(folder / "systems.csv", draw())
systems = read_systems(folder / "systems.csv")
assert systems == draw()
best = population_constants()
for s in sorted(systems, key=lambda s: s.name)[i::m]:
    path = folder / f"fixed__{s.name}.json"
    if path.exists():
        continue
    env = search.make_env(s)
    record = {"no_action": evaluate(NO_ACTION, None, env, 2000, "score").mean, "rules": {}}
    for name in RULES:
        program = load_program(RULES[name])
        r = tune(program, env, [program.clean_constants()], starts_count=2, evaluations=450, episodes=200, seed=0, final_episodes=2000)
        options = {"population": best[name]["constants"], "tuned": r.constants}
        chosen = min(options, key=lambda k: evaluate(program, options[k], env, 2000, "search", FRESH).mean)
        x, y = (evaluate(program, c, env, 2000, "score") for c in (options["population"], options[chosen]))
        record["rules"][name] = dict(transfer=x.mean, transfer_se=x.se, own=y.mean, own_se=y.se, chosen=chosen, constants=r.constants)
    path.write_text(json.dumps(record))
    print(s.name, s.stratum, s.n, {k: (round(v["transfer"], 2), round(v["own"], 2)) for k, v in record["rules"].items()}, flush=True)
