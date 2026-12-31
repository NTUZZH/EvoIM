"""Genetic programming on a population with a grammar that covers the operations of the rules written by language models.

Additions to ``evoim.population.gp``:

* numbers: ``power`` (tuned exponent 0.1 to 3 of the absolute value), ``sqrt``, ``decay`` = exp(-|x|), ``rank`` of a component in its system
  (0 for the largest value), ``ite`` (if-else on a condition);
* conditions: ``farm`` (the system is a wind farm) and ``paid`` (a repair of this step opens the campaign; only in the tree of the inspections, which is
  evaluated after the repairs);
* identical subtrees are written once with the same constants.
"""
from __future__ import annotations

import numpy as np

from evoim.baselines import gp
from evoim.population import gp as small
from evoim.program import ProgramError

EXPONENT = (0.1, 3.0, "log")
gp.UNARY.update(sqrt="np.sqrt(np.abs({}))", decay="np.exp(-np.abs({}))", rank="np.argsort(np.argsort(-{}, axis=1), axis=1)")
gp.TRUTH |= {"farm", "paid"}

_children, _skeleton = gp.children, gp.skeleton


def children(node):
    return [] if node[0] in ("farm", "paid") else [1] if node[0] == "power" else [1, 2, 3] if node[0] == "ite" else _children(node)


def skeleton(node):
    return ("power", skeleton(node[1])) if node is not None and node[0] == "power" else _skeleton(node)


gp.children, gp.skeleton = children, skeleton
small.skeleton = skeleton


class _Table(small._Table):
    def numbers(self, node):
        op = node[0]
        if op == "power":
            return np.abs(self.numbers(node[1])) ** node[2]
        if op == "sqrt":
            return np.sqrt(np.abs(self.numbers(node[1])))
        if op == "decay":
            return np.exp(-np.abs(self.numbers(node[1])))
        if op == "rank":
            return np.argsort(np.argsort(-self.numbers(node[1]), axis=1, kind="stable"), axis=1, kind="stable").astype(float)
        if op == "ite":
            return np.where(self.truth(node[1]), self.numbers(node[2]), self.numbers(node[3]))
        return super().numbers(node)

    def truth(self, node):
        op, v = node[0], self.values
        if op in ("above", "below"):
            x = self.numbers(node[1])
            return x > node[2] if op == "above" else x < node[2]
        if op == "is":
            return v[node[1]] == node[2]
        if op == "every":
            return (v["s", "horizon"] - v["s", "steps_left"]) % node[1] == 0
        if op == "greater":
            return self.numbers(node[1]) > self.numbers(node[2])
        if op == "farm":
            return v["s", "tolerated"] == 0
        if op == "paid":                                       # not known here: both values occur
            return np.arange(v["s", "n"].shape[0])[:, None] % 2 == 0
        if op == "not":
            return ~self.truth(node[1])
        if op in ("and", "or"):
            a, b = self.truth(node[1]), self.truth(node[2])
            return a & b if op == "and" else a | b
        x = self.numbers(node[1])                              # top; the sampled share stands for the count
        if node[3] is not None:
            x = np.where(self.truth(node[3]), x, -np.inf)
        rank = np.argsort(np.argsort(-x, axis=1), axis=1)
        share = node[2] if isinstance(node[2], float) else node[2] / 100
        return (rank < np.maximum(1, share * v["s", "n"])) & np.isfinite(x)


class Probe(small.PopulationProbe):
    def __init__(self, envs, seed):
        super().__init__(envs, seed)
        for table in self.tables:
            table.__class__ = _Table


class Grammar(small.Grammar):
    def number(self, rng, depth_left, full=False):
        node = super().number(rng, depth_left, full)
        u = rng.random()
        if u < 0.07:
            return "power", node, gp._draw(rng, EXPONENT)
        if u < 0.14:
            return "ite", self.simple_truth(rng), node, super().number(rng, max(1, depth_left - 1), full)
        return node

    def simple_truth(self, rng):
        u = rng.random()
        return ("farm",) if u < 0.06 else ("paid",) if u < 0.12 else super().simple_truth(rng)


class Translation(small.Translation):
    def __init__(self, individual, probe, values=None):
        self.probe, self.values = probe, values or {}
        self.entries, self.fields, self.counts, self.memo = [], {("a", "pf"): None}, {}, {}
        self.uses_paid, trees, found = False, dict(individual), {}
        for code in (2, 1):                                    # repairs first: inspections may join their campaign
            self.slot = code
            found[code] = (None, None) if trees[code] is None else self.express(trees[code])
        self.individual = tuple((code, found[code][1]) for code, _ in individual)
        body = []
        if found[2][0]:
            body.append(f"repair = {gp._outer(found[2][0])}")
        if self.uses_paid:
            if not found[2][0]:
                raise ProgramError("interface", "no repairs that could open a campaign")
            self.fields.update({("a", "level"): None, ("s", "units"): None})
            body.append("paid = np.any(repair & ((level == 1) | (units == 1)), axis=1, keepdims=True)")
        body.append("action = np.full(pf.shape, NO_ACTION)")
        if found[1][0]:
            body += [f"inspect = {gp._outer(found[1][0])}", "action = np.where(inspect, INSPECT, action)"]
        if found[2][0]:
            body.append("action = np.where(repair, REPAIR, action)")
        head = [f'{name} = {"assets" if table == "a" else "system"}["{name}"]' for table, name in self.fields]
        self.text = ("PARAMS = {" + "".join(f"\n    {e}," for e in self.entries) + ("\n" if self.entries else "") + "}\n\n"
                     "def policy(assets, system, t, memory, c):\n    " + "\n    ".join(head + body) + "\n    return action, pf\n")

    def express(self, node):
        if node not in self.memo:
            self.memo[node] = self._express(node)
        elif self.slot == 2 and "paid" in repr(node):
            raise ProgramError("interface", "a repair cannot depend on itself")
        return self.memo[node]

    def _express(self, node):
        op = node[0]
        if op == "farm":
            self.fields.setdefault(("s", "tolerated"))
            return "(tolerated == 0)", node
        if op == "paid":
            if self.slot == 2:
                raise ProgramError("interface", "a repair cannot depend on itself")
            self.uses_paid = True
            return "paid", node
        if op == "power":
            inner, tree = self.express(node[1])
            text, value = self.constant("exponent", node[2], EXPONENT)
            return f"(np.abs({inner}) ** {text})", (op, tree, value)
        if op == "ite":
            parts = [self.express(x) for x in node[1:]]
            return f"np.where({gp._outer(parts[0][0])}, {gp._outer(parts[1][0])}, {gp._outer(parts[2][0])})", (op, *(p[1] for p in parts))
        return super().express(node)


gp.Translation = Translation


class FullGP(small.PopulationGP):
    def __init__(self, config, folder, constants):
        super().__init__(config, folder, constants)
        self.probe = Probe(small.training(config.evaluation).envs, config.seed)
        self.grammar = Grammar(self.probe, False, config)
