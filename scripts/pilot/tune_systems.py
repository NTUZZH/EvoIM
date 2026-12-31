"""Tune every rule on every system (search stream) and score it (score stream). One worker per ``--part i/m``."""
import argparse

from common import (EVALUATIONS, EXPLORATORY, FINAL, OUT, RULES, SCORE, STARTS, TUNE, Clock, append, evaluate, load_program, records,
                    systems)
from evoim.tuner import tune

p = argparse.ArgumentParser()
p.add_argument("--part", default="0/1")
p.add_argument("--groups", nargs="+", default=["train", "benchmark", "test"])
p.add_argument("--exploratory", action="store_true")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--out", default=str(OUT / "per_system.jsonl"))
a = p.parse_args()
part, parts = map(int, a.part.split("/"))
done = {(r["system"], r["rule"], r["seed"]) for r in records(a.out)}
todo = [s for g in a.groups for s in systems() if s.group == g][part::parts]
for s in todo:
    env = None
    for name, text in (EXPLORATORY if a.exploratory else RULES).items():
        if (s.name, name, a.seed) in done:
            continue
        env = env or s.make_env()
        program = load_program(text)
        with Clock() as clock:
            r = tune(program, env, [program.clean_constants()], starts_count=STARTS, evaluations=EVALUATIONS, episodes=TUNE,
                     seed=a.seed, final_episodes=FINAL)
        with Clock() as score:
            e = evaluate(program, r.constants, env, SCORE, "score")
        append(a.out, dict(system=s.name, rule=name, seed=a.seed, constants=r.constants, search_cost=r.cost, cost=e.mean,
                           se=e.se, parts=e.parts, evaluations=r.evaluations, episodes=r.episodes, cpu=clock.cpu,
                           wall=clock.wall, score_cpu=score.cpu, nodes=env.beliefs.tree.nodes))
        print(s.name, s.n, name, round(e.mean, 2), round(e.se, 2), f"{clock.cpu:.1f}s", flush=True)
