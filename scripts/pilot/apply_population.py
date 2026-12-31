"""Apply the population constants to all systems and choose the per-system reference of every rule.

The reference is the better of the constants tuned for the system and the population constants on 2,000 search episodes
that no tuning run has used. Costs come from the score stream. One worker per ``--part i/m``.
"""
import argparse

import numpy as np

from common import EXPLORATORY, FRESH, OUT, RULES, SCORE, Clock, append, evaluate, load_program, records, systems
from evoim.prompts.initial import NO_ACTION

p = argparse.ArgumentParser()
p.add_argument("--part", default="0/1")
p.add_argument("--population", default=str(OUT / "population.jsonl"))
p.add_argument("--out", default=str(OUT / "applied.jsonl"))
a = p.parse_args()
part, parts = map(int, a.part.split("/"))
best = {}
for r in records(a.population):
    if r["rule"] not in best or r["objective"] < best[r["rule"]]["objective"]:
        best[r["rule"]] = r
tuned = {}
for r in records(OUT / "per_system.jsonl") + records(OUT / "per_system_exploratory.jsonl"):
    tuned.setdefault((r["system"], r["rule"]), []).append(r)
done = {r["system"] for r in records(a.out)}
for s in systems()[part::parts]:
    if s.name in done:
        continue
    env = s.make_env()
    record = dict(system=s.name, no_action=evaluate(NO_ACTION, None, env, SCORE, "score").mean, rules={})
    costs = {}
    with Clock() as clock:
        for name in best:
            program = load_program({**RULES, **EXPLORATORY}[name])
            options = {"population": best[name]["constants"], **{f"tuned{r['seed']}": r["constants"]
                                                                  for r in tuned.get((s.name, name), [])}}
            search = {k: evaluate(program, c, env, 2000, "search", FRESH).mean for k, c in options.items()}
            chosen = min(search, key=search.get)
            transfer = evaluate(program, options["population"], env, SCORE, "score")
            own = evaluate(program, options[chosen], env, SCORE, "score")
            costs[name] = transfer.cost
            gap = transfer.cost - own.cost
            record["rules"][name] = dict(
                transfer=transfer.mean, transfer_se=transfer.se, own=own.mean, own_se=own.se, chosen=chosen,
                own_search=search[chosen], gap_se=float(gap.std(ddof=1) / np.sqrt(gap.size)), parts=transfer.parts,
                own_parts=own.parts)
    if {"R-cb", "R-raw"} <= set(costs):
        d = costs["R-cb"] - costs["R-raw"]
        record["cb_minus_raw"], record["cb_minus_raw_se"] = float(d.mean()), float(d.std(ddof=1) / np.sqrt(d.size))
    record["cpu"] = clock.cpu
    append(a.out, record)
    print(s.name, {k: (round(v["transfer"], 2), round(v["own"], 2)) for k, v in record["rules"].items()}, flush=True)
