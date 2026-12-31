"""Backend for a search on one system with the fields of the population search (Study 3): same cascade, report for one system."""
from __future__ import annotations

import numpy as np

from evoim.evaluator import standard_error
from evoim.feedback import _num, _signed
from evoim.population import search


def report(t, found, cost, parts, groups, note=""):
    s, r, own = t.systems[0], found[0], t.reference()[0] if "heuristic" in groups else None
    b, norm = r.behavior, t.norms[0]
    lines = [f"SYSTEM: {search._FAMILY[s.family]}, n = {s.n}"] + ([f"NOTE: {note}"] if note else [])
    lines.append(f"NORMALIZED COST (lower is better): {cost.mean():.4g} (standard error {standard_error(cost):.2g}); 1 is the cost of a fixed rule tuned for this system")
    lines.append(f"BREAKDOWN of the normalized cost: {search._values(parts)}")
    lines.append(f"ACTIONS per component and episode: inspections {_num(b.per_component(1))} | repairs {_num(b.per_component(2))}")
    if b.classes:
        lines.append("ACTIONS by level: " + "; ".join(f"{name}: inspections {_num(b.class_counts[:, m, 0].mean() / b.class_sizes[m])} | repairs "
                                                       f"{_num(b.class_counts[:, m, 1].mean() / b.class_sizes[m])}" for m, name in enumerate(b.classes)))
    lines.append("ACTIONS per component by third of the horizon (inspect/repair): "
                 + " | ".join("/".join(f"{x:.2f}" for x in row) for row in b.counts.mean(axis=0) / b.n))
    lines.append(f"STEPS with at least one action: {b.active_steps.mean():.1f} of {b.horizon}")
    if own:
        lines.append("DIFFERENCE to the fixed rule tuned for this system: "
                     + " | ".join(f"{k} {(r.parts.get(k, 0) - own.parts.get(k, 0)) / norm:+.3f}" for k in parts) + "; "
                     + " | ".join(f"{name} {_signed(b.per_component(c) - own.behavior.per_component(c))}" for c, name in ((1, "inspections"), (2, "repairs"))))
    worst = np.argsort(-r.cost)[:len(r.cost) // 20]
    lines.append(f"TAIL: 95th percentile {np.quantile(cost, 0.95):.3g}; the most expensive 5% of the episodes differ from the average by "
                 + " | ".join(f"{k} {(b.parts[k][worst].mean() - b.parts[k].mean()) / norm:+.3f}" for k in b.parts))
    return "\n".join(lines)


search.report = report
evaluate = search.evaluate


def describe(spec):
    out = search.describe(spec)
    return {**out, "n": search.training(spec["options"]).envs[0].n}


def idle_course(env):
    """pf without any action after 5, 10 and 20 steps, one row per kind of component."""
    env.reset(1, "search")
    pf = [env.features()[0]["pf"][0].copy()]
    while not env.done:
        pf.append(env.features()[0]["pf_next"][0].copy())
        env.step(np.zeros((1, env.n)))
    return np.array([[pf[t][j] for t in (5, 10, 20)] for j in range(2)])
