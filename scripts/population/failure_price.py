"""How does the printed portable rule respond to a higher failure price? Simulation on the 12 training systems.

    python scripts/population/failure_price.py

Writes results/population/failure_price.csv: per system and factor on the failure price, the spending on inspections,
repairs, and campaigns and the charged failure risk without its price, all relative to the factor 1 (1 where nothing is spent).
"""
import csv
import dataclasses

import numpy as np
from setup import OUT, systems  # isort: skip

from evoim.evaluator import evaluate
from evoim.population import search
from printed_rule import program

FACTORS, EPISODES = (1, 1.5, 2, 4), 2000
NAMES = ("inspection", "repair", "campaign", "risk")

rule, rows = program(), []
for s in systems("train"):
    base = None
    for k in FACTORS:
        changed = dataclasses.replace(s, failure_factor=s.failure_factor * k)
        parts = evaluate(rule, None, search.make_env(changed), EPISODES, "search").parts
        value = {n: parts.get(n, 0.0) / (k if n == "risk" else 1) for n in NAMES}
        base = base or value
        rows.append(dict(system=s.name, family=s.family, n=s.n, factor=k, **{n: value[n] / base[n] if base[n] else 1.0 for n in NAMES}))
with open(OUT / "failure_price.csv", "w", newline="") as f:
    w = csv.DictWriter(f, list(rows[0]))
    w.writeheader()
    w.writerows({k: f"{v:.4f}" if isinstance(v, float) else v for k, v in r.items()} for r in rows)
for k in FACTORS[1:]:
    g = [r for r in rows if r["factor"] == k]
    print(f"failure price x {k}: " + "; ".join(f"{n} median {np.median([r[n] for r in g]):.3f}, higher in {sum(r[n] > 1.0005 for r in g)}, lower in {sum(r[n] < 0.9995 for r in g)}" for n in NAMES))
