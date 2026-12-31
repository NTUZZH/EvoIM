"""Tune one set of constants per rule for the 12 training systems, starting from three seeds."""
import argparse

from common import (EVALUATIONS, EXPLORATORY, FINAL, OUT, RULES, STARTS, TUNE, Clock, append, evaluate, load_program, records, systems)
from evoim.population.tuning import Population, tune_population

p = argparse.ArgumentParser()
p.add_argument("--rules", nargs="+", default=list(RULES))
p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
p.add_argument("--evaluations", type=int, default=EVALUATIONS)
p.add_argument("--starts", type=int, default=STARTS)
p.add_argument("--without", nargs="*", default=[], help="training systems left out")
p.add_argument("--out", default=str(OUT / "population.jsonl"))
a = p.parse_args()

train = [s for s in systems() if s.group == "train" and s.name not in a.without]
tuned = [r for r in records(OUT / "per_system.jsonl") if r["seed"] == 0]
norms = [min(r["search_cost"] for r in tuned if r["system"] == s.name) for s in train]
assert all(sum(r["system"] == s.name for r in tuned) == len(RULES) for s in train), "tune the training systems first"
population = Population([s.make_env() for s in train], norms)
done = {(r["rule"], r["seed"]) for r in records(a.out)}
for name in a.rules:
    program = load_program({**RULES, **EXPLORATORY}[name])
    evaluate(program, None, population.envs[0], 2)
    for seed in a.seeds:
        if (name, seed) in done:
            continue
        with Clock() as clock:
            r = tune_population(program, population, [program.clean_constants()], starts_count=a.starts,
                                evaluations=a.evaluations, episodes=TUNE, seed=seed, final_episodes=FINAL)
        nodes = [e.beliefs.tree.nodes for e in population.envs]
        append(a.out, dict(rule=name, seed=seed, constants=r.constants, objective=r.cost, evaluations=r.evaluations,
                           episodes=r.episodes, cpu=clock.cpu, wall=clock.wall, norms=norms, nodes=nodes,
                           history=r.history[::5]))
        print(name, seed, round(r.cost, 4), r.constants, f"{clock.cpu:.0f}s CPU, {r.evaluations} candidates", flush=True)
