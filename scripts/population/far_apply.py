"""Study 2, second part: scores all finished portable rules on the systems outside the training ranges, without tuning."""
import json

from setup import OUT, load_program

from evoim.evaluator import evaluate
from evoim.population import search
from evoim.population.envs import read_systems

systems = read_systems(OUT / "far/systems.csv")
envs = None
for path in sorted((OUT / "scores").glob("*.json")):
    done = json.loads(path.read_text())
    for variant in ("best", "pruned"):
        out = OUT / "far" / f"rule__{done['run']}__{variant}.json"
        if variant not in done or out.exists():
            continue
        envs = envs or [search.make_env(s) for s in systems]
        program, costs = load_program(done[variant]["text"]), {}
        for s, env in zip(systems, envs):
            r = evaluate(program, None, env, 2000, "score")
            costs[s.name] = dict(cost=r.mean, se=r.se, parts=r.parts)
        out.write_text(json.dumps({"run": done["run"], "variant": variant, "text": done[variant]["text"], "costs": costs}))
        print(out.name, flush=True)
