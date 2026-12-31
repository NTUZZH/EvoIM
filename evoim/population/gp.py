"""Genetic programming on a population of systems, with the evaluator of ``evoim.population.search``.

The search of ``evoim.baselines.gp`` with three changes that the population needs or that give it the forms of the initial rules:

* Terminals are the fields that vary between or within the training systems; the bounds of a threshold come from sampled states of all of them.
* ``top`` selects a tuned share of the components, because a fixed number does not carry over to other sizes.
* Two more operators: ``("times", x, c)``, a number tree times a tuned factor (0.01 to 100), and ``pos``, the positive part. A threshold can
  therefore be a multiple of a price, as in R-money and R-cb. The largest depth is 8, the depth of R-cb.
"""
from __future__ import annotations

import zlib
from dataclasses import asdict

import numpy as np

from evoim.baselines import gp
from evoim.baselines.runs import BaselineRun
from evoim.population.search import training

FACTOR = (0.01, 100.0, "log")
SHARE = (0.01, 1.0, "log")
ROWS = 300                                   # sampled states per system
gp.UNARY["pos"] = "np.maximum({}, 0)"

_children, _kind, _skeleton, _depth = gp.children, gp.kind, gp.skeleton, gp.depth


def children(node):
    return [1] if node[0] == "times" else _children(node)


def kind(node):
    return kind(node[1]) if node[0] == "times" else _kind(node)


def skeleton(node):
    return ("times", skeleton(node[1])) if node is not None and node[0] == "times" else _skeleton(node)


def depth(node):
    return depth(node[1]) if node[0] == "times" else _depth(node)


gp.children, gp.kind, gp.skeleton, gp.depth = children, kind, skeleton, depth


class _Table(gp.Probe):
    """Sampled states of one system."""

    def __init__(self, env, seed):
        super().__init__(env, seed=seed)

    def numbers(self, node):
        if node[0] == "times":
            return node[2] * self.numbers(node[1])
        if node[0] == "pos":
            return np.maximum(self.numbers(node[1]), 0)
        return super().numbers(node)


class PopulationProbe:
    def __init__(self, envs, seed: int):
        self.tables = []
        for env in envs:
            table = _Table.__new__(_Table)
            table.values = self._sample(env, seed)
            self.tables.append(table)
        self.n, self.horizon, self.codes = max(e.n for e in envs), max(e.horizon for e in envs), [1, 2]
        joined = {k: np.concatenate([t.values[k].ravel() for t in self.tables]) for k in self.tables[0].values}
        varying = {k: v for k, v in joined.items() if np.ptp(v) > 0}
        self.classes = {k: [int(x) for x in np.unique(v)] for k, v in varying.items()
                        if np.unique(v).size <= 3 and set(np.unique(v)) <= {0.0, 1.0, 2.0}}
        self.asset_fields = sorted(k for a, k in varying if a == "a" and (a, k) not in self.classes)
        self.system_fields = sorted(k for s, k in varying if s == "s" and (s, k) not in self.classes)
        self.flags = [(k, c) for k, classes in sorted(self.classes.items()) for c in classes]
        self.all_assets = sorted(k for a, k in joined if a == "a")
        self.cache = {}

    @staticmethod
    def _sample(env, seed, episodes=gp.PROBE_EPISODES):
        """States under no, rare and frequent random actions, as in ``evoim.baselines.gp.Probe``."""
        rng = np.random.default_rng([seed, zlib.crc32(env.name.encode())])
        rate = np.array([0.0, 0.08, 0.3])[np.arange(episodes) % 3][:, None]
        env.reset(episodes, "search")
        found = {}
        while not env.done:
            for letter, table in zip("as", env.features()):
                for name in table:
                    x = np.asarray(table[name], dtype=float)
                    found.setdefault((letter, name), []).append(np.array(x) if letter == "a" else np.broadcast_to(x, (episodes, 1)).copy())
            acts = rng.random((episodes, env.n)) < rate
            env.step(np.where(acts, rng.choice([1, 2], (episodes, env.n)), 0), rng.random((episodes, env.n)))
        rows = rng.permutation(episodes * env.horizon)[:ROWS]
        return {k: np.concatenate(v)[rows] for k, v in found.items()}

    def numbers(self, node):
        return np.concatenate([np.ravel(t.numbers(node)) for t in self.tables])

    def bounds(self, node):
        if node not in self.cache:
            self.cache[node] = gp.Probe.bounds(self, node)
        return self.cache[node]


class Grammar(gp.Grammar):
    def number(self, rng, depth_left, full=False):
        node = super().number(rng, depth_left, full)
        return ("times", node, gp._draw(rng, FACTOR)) if node[0] != "times" and rng.random() < 0.15 else node


class Translation(gp.Translation):
    def express(self, node):
        if node[0] == "times":
            inner, tree = self.express(node[1])
            text, value = self.constant("factor", node[2], FACTOR)
            return f"({text} * {inner})", ("times", tree, value)
        if node[0] == "top":
            score, tree = self.express(node[1])
            share = node[2] if isinstance(node[2], float) else node[2] / self.probe.n
            text, value = self.constant("share", share, SHARE)
            count = f'np.maximum(1, {text} * n)'
            self.fields.setdefault(("s", "n"))
            if node[3] is None:
                return f"top({gp._outer(score)}, {count})", ("top", tree, value, None)
            mask, inside = self.express(node[3])
            return f"top({gp._outer(score)}, {count}, {gp._outer(mask)})", ("top", tree, value, inside)
        return super().express(node)


gp.Translation = Translation


def initial(setting, probe, budget):
    """R-money, R-cb (lookahead 6 steps, the tuned value) and no action, with the tuned constants."""
    a = lambda k: ("a", k)                                              # noqa: E731
    s = lambda k: ("s", k)                                              # noqa: E731
    m, c = setting["R-money"], setting["R-cb"]
    level = ("mul", ("mul", a("cost_failure"), a("importance")), a("pf"))
    over = lambda x, price, factor: ("greater", x, ("times", a(price), factor))      # noqa: E731
    left = s("steps_left")
    repair = ("or", ("and", ("and", ("is", ("a", "last_outcome"), 1), over(level, "cost_repair", m["tau_det"])), ("above", left, m["e_rep"])),
              over(level, "cost_repair", m["tau_rep"]))
    inspect = ("and", ("and", ("top", level, m["share"], over(level, "cost_inspect", m["tau_ins"])), ("above", left, m["e_ins"])),
               ("every", m["period"]))
    gain = ("sub", a("repair_gain_6"), ("times", a("cost_repair"), c["a"]))
    value = ("sub", a("inspection_value_6"), ("times", a("cost_inspect"), c["b"]))
    net = ("sum", ("add", ("pos", gain), ("pos", value)))
    worth = ("greater", net, ("times", s("campaign_price"), c["c"]))
    cb = lambda x, price, factor: ("and", over(x, price, factor), worth)             # noqa: E731
    return [("R_money", ((1, inspect), (2, repair))),
            ("R_cb", ((1, cb(a("inspection_value_6"), "cost_inspect", c["b"])), (2, cb(a("repair_gain_6"), "cost_repair", c["a"])))),
            ("no_action", ((1, None), (2, None)))]


gp.initial_individuals = initial
gp.simulated_episodes = lambda spec, task, result: result.get("tuner_episodes", 0)


class PopulationGP(gp.GPSearch):
    """``config.evaluation`` holds the options of ``evoim.population.search``; ``constants`` those of the initial rules."""

    def __init__(self, config: gp.GPConfig, folder, constants: dict):
        from evoim.loop import EvaluationPool
        self.config, self.setting = config, constants
        self.probe = PopulationProbe(training(config.evaluation).envs, config.seed)
        self.spec = {"setting": config.setting, "seed": config.seed, "tuner": True, "feedback_groups": [],
                     "options": config.evaluation}
        recorded = {k: v for k, v in asdict(config).items() if k not in ("workers", "evaluation_timeout_s")}
        self.run_files = BaselineRun(folder, config.setting, config.seed, "gp", config.profile, config.structures, recorded, resume=True)
        self.pool = EvaluationPool("evoim.population.search", self.spec, config.workers, config.evaluation_timeout_s)
        self.grammar = Grammar(self.probe, False, config)
        self.key = zlib.crc32(config.setting.encode())
        self.rng = np.random.default_rng([config.seed, self.key, 3])
        self.seen, self.population, self.used = set(), [], 0
