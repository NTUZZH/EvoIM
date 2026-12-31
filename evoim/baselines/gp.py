"""Strongly typed genetic programming over the primitives of the policy programs.

Individual
    One tree with a truth value per action of the setting (inspect, repair, and for roads major repair and
    replace), and a numerical tree for the priority when the setting has a budget. A component receives the
    strongest action whose tree is true. An action without a tree is never requested. This is the multi-tree form
    of genetic programming hyper-heuristics with one tree per decision.

Primitives
    Truth values: ``x > c`` and ``x < c`` for a feature or an expression, equality with a class for features with up to
    three classes, ``t % c == 0``, ``x > y``, the ``c`` components with the highest score inside a mask (``top``), and,
    or, not. Numbers: the features that vary in the setting, ``+ - *``, ``a / (1 + |b|)``, minimum, maximum, ``-a``, and
    the sum, maximum and mean over the components of a system. The memory of the interface is not used; the features
    already hold the steps since the last inspection and repair.

Constants
    Every ``c`` becomes an entry of PARAMS. Its bounds and its scale follow from the values that the compared
    expression takes on sampled states, which come from ``PROBE_EPISODES`` episodes of the search stream with random
    actions. The tuner of the main search sets the values, and offspring inherit the tuned values.

Evaluation
    A tree is translated into a policy program, so the limits, the complexity and the cost come from the code of the
    main search. Every structure is tuned with the full budget: the rejection of untuned rules far above the expert
    heuristic is switched off, because the untuned constants are random numbers and not proposals.

Search
    The population starts with the initial rules of the main search, which do not count, and with random trees (ramped
    half-and-half). A generation creates ``population`` new structures: two parents by tournaments, crossover of
    subtrees of the same type or exchange of the tree of one action, otherwise mutation of a subtree. A structure that
    was evaluated before is not evaluated again; the variation is repeated until a new structure appears. The next
    population holds the best ``elites`` rules and the new ones. The search ends after ``structures`` evaluations.
    The default population of 25 comes from a pilot on struct_uc_10 and owf_1_cc with 200 structures and three seeds:
    it had a lower mean cost than a population of 50 in both settings. The
    tournament sizes 4 and 7 could not be told apart.
"""
from __future__ import annotations

import zlib
from dataclasses import asdict, dataclass, field

import numpy as np

from evoim.archive import structure_key
from evoim.baselines.runs import BaselineRun, fill, simulated_episodes
from evoim.envs.base import INSPECT, REPAIR
from evoim.evaluator import environment
from evoim.program import ProgramError, load_program

PROBE_EPISODES = 60
SAMPLE_ROWS = 1500
ACTION_TEXT = {1: ("inspect", "INSPECT"), 2: ("repair", "REPAIR"), 3: ("major", "MAJOR_REPAIR"), 4: ("replace", "REPLACE")}
BINARY = {"add": "({} + {})", "sub": "({} - {})", "mul": "({} * {})", "div": "({} / (1 + np.abs({})))",
          "min": "np.minimum({}, {})", "max": "np.maximum({}, {})"}
UNARY = {"neg": "(-{})"}
REDUCE = {"sum": "system_sum({})", "largest": "system_max({})", "mean": "system_mean({})"}
COMMUTATIVE = {"and", "or", "add", "mul", "min", "max"}
TRUTH = {"above", "below", "is", "every", "greater", "top", "and", "or", "not"}
MAX_TRIALS = 200
LOG_RATIO = 20.0             # a threshold gets a log scale when the largest value exceeds this multiple of the median


@dataclass
class GPConfig:
    setting: str
    seed: int = 1
    structures: int = 400
    evaluation: dict = field(default_factory=dict)       # entries of the evaluation budget, as in the main search
    profile: str = "small"
    population: int = 25
    elites: int = 5
    tournament: int = 4
    crossover: float = 0.8
    init_depth: tuple = (1, 3)                            # ramped half-and-half
    mutation_depth: int = 2
    max_depth: int = 5
    workers: int = 3
    evaluation_timeout_s: float = 3600.0


# ------------------------------------------------------------------------------------------ terminals
class Probe:
    """Sampled states of a setting: which features vary, and the range of any numerical expression."""

    def __init__(self, env, episodes: int = PROBE_EPISODES, seed: int = 0):
        rng = np.random.default_rng([seed, zlib.crc32(env.name.encode())])
        self.n, self.horizon = env.n, env.horizon
        self.codes = [int(a) for a in env.actions if a]
        # a third of the episodes without actions, the others with rare or frequent random actions
        rate = np.array([0.0, 0.08, 0.3])[np.arange(episodes) % 3][:, None]
        env.reset(episodes, "search")
        assets, system = {}, {}
        while not env.done:
            a, s = env.features()
            for name in a:
                assets.setdefault(name, []).append(np.array(a[name], dtype=float))
            for name in s:
                system.setdefault(name, []).append(np.broadcast_to(np.asarray(s[name], dtype=float),
                                                                   (episodes, 1)).copy())
            acts = rng.random((episodes, env.n)) < rate
            env.step(np.where(acts, rng.choice(self.codes, (episodes, env.n)), 0), rng.random((episodes, env.n)))
        rows = rng.permutation(episodes * self.horizon)[:SAMPLE_ROWS]
        values = {**{("a", k): np.concatenate(v)[rows] for k, v in assets.items()},
                  **{("s", k): np.concatenate(v)[rows] for k, v in system.items()}}
        values = {k: v for k, v in values.items() if np.ptp(v) > 0}
        self.values = values
        self.classes = {k: [int(x) for x in np.unique(v)] for k, v in values.items()
                        if np.unique(v).size <= 3 and set(np.unique(v)) <= {0.0, 1.0, 2.0}}
        self.asset_fields = sorted(k for a, k in values if a == "a" and (a, k) not in self.classes)
        self.system_fields = sorted(k for s, k in values if s == "s" and (s, k) not in self.classes)
        self.flags = [(k, c) for k, classes in sorted(self.classes.items()) for c in classes]
        self.all_assets = sorted(assets)

    def numbers(self, node) -> np.ndarray:
        """Values of a numerical tree on the sampled states."""
        op = node[0]
        if op in ("a", "s"):
            return self.values[node]
        parts = [self.numbers(child) for child in node[1:]]
        with np.errstate(all="ignore"):
            if op == "neg":
                return -parts[0]
            if op == "add":
                return parts[0] + parts[1]
            if op == "sub":
                return parts[0] - parts[1]
            if op == "mul":
                return parts[0] * parts[1]
            if op == "div":
                return parts[0] / (1 + np.abs(parts[1]))
            if op == "min":
                return np.minimum(*parts)
            if op == "max":
                return np.maximum(*parts)
            reduce = {"sum": np.sum, "largest": np.max, "mean": np.mean}[op]
            return reduce(parts[0], axis=1, keepdims=True)

    def bounds(self, node) -> tuple | None:
        """Lower bound, upper bound and scale of a threshold on the tree, or None when it does not vary."""
        x = self.numbers(node)
        low, high = float(x.min()), float(x.max())
        if not np.isfinite([low, high]).all() or not high > low or max(-low, high) > 1e12:
            return None
        if np.array_equal(x, np.rint(x)) and high - low <= 1000:
            return int(low) - 1, int(high), "int"
        if low >= -1e-12 * high:                             # a probability of zero can carry a rounding error
            positive = x[x > 0]
            if high > LOG_RATIO * float(np.median(positive)):
                return _round(max(float(positive.min()), high * 1e-8)), _round(high), "log"
        return _round(low), _round(high), "linear"


def _round(x: float) -> float:
    return float(f"{x:.3g}")


# ------------------------------------------------------------------------------------------ trees
# A tree is a nested tuple. Truth values: ("above", x, c), ("below", x, c), ("is", (table, field), class),
# ("every", c), ("greater", x, y), ("top", x, c, mask or None), ("and", p, q), ("or", p, q), ("not", p). Numbers:
# ("a", field), ("s", field), (binary, x, y), ("neg", x), (reduction, x). An individual is a tuple of pairs (action code, tree or
# None); the code 0 stands for the priority.
def kind(node) -> str:
    """Type of a tree: ``truth``, ``component`` (one number per component) or ``system`` (one per system)."""
    if node[0] in TRUTH:
        return "truth"
    return "system" if node[0] == "s" or node[0] in REDUCE else "component"


def children(node) -> list[int]:
    """Positions of the subtrees inside a tree."""
    return {"above": [1], "below": [1], "is": [], "every": [], "greater": [1, 2], "not": [1], "a": [], "s": [],
            "top": [1] + ([3] if node[0] == "top" and node[3] else [])}.get(node[0], list(range(1, len(node))))


def depth(node) -> int:
    """Depth in decisions and operators; a comparison of a feature with a constant has depth 1."""
    inner = [depth(node[i]) for i in children(node)]
    leaf = node[0] in ("above", "below") and node[1][0] in ("a", "s")
    return 1 if leaf or not inner else 1 + max(inner)


def positions(node, path=()) -> list[tuple]:
    """Paths of all subtrees with their types."""
    out = [(path, kind(node))]
    for i in children(node):
        out += positions(node[i], path + (i,))
    return out


def subtree(node, path):
    for i in path:
        node = node[i]
    return node


def replaced(node, path, new):
    if not path:
        return new
    i = path[0]
    return node[:i] + (replaced(node[i], path[1:], new),) + node[i + 1:]


def skeleton(node):
    """The tree without the values of its constants."""
    if node is None:
        return ("none",)
    if node[0] in ("above", "below"):
        return node[0], skeleton(node[1])
    if node[0] == "every":
        return ("every",)
    if node[0] == "top":
        return "top", skeleton(node[1]), skeleton(node[3])
    if node[0] in ("is", "a", "s"):
        return node
    return (node[0], *(skeleton(c) for c in node[1:]))


def canonical(node):
    """Same meaning in one form: ordered operands of commutative operators, no double negation, no repeated operand."""
    if node is None or not children(node):
        return node
    for i in children(node):
        node = node[:i] + (canonical(node[i]),) + node[i + 1:]
    op = node[0]
    if op in ("not", "neg") and node[1][0] == op:
        return node[1][1]
    if op in COMMUTATIVE and kind(node[1]) == kind(node[2]):
        first, second = sorted(node[1:], key=lambda c: repr((skeleton(c), c)))
        if op in ("and", "or", "min", "max") and first == second:
            return first
        if op in ("and", "or") and first[0] in ("above", "below") and first[:2] == second[:2]:
            stricter = max if (first[0] == "above") == (op == "and") else min     # two thresholds on one expression
            return (*first[:2], stricter(first[2], second[2]))
        return op, first, second
    return node


class Grammar:
    """Random trees and variation for one setting."""

    def __init__(self, probe: Probe, budget: bool, config: GPConfig):
        self.probe, self.budget, self.config = probe, budget, config
        self.slots = probe.codes + ([0] if budget else [])

    # ---------------------------------------------------------------- random trees
    def number(self, rng, depth_left: int, full: bool = False):
        p = self.probe
        if depth_left <= 1 or (not full and rng.random() < 0.4):
            return "a", str(rng.choice(p.asset_fields))
        op = str(rng.choice(list(BINARY) + list(UNARY)))
        if op in UNARY:
            return op, self.number(rng, depth_left - 1, full)
        second = self.system_number(rng) if p.system_fields and rng.random() < 0.2 else self.number(rng, depth_left - 1, full)
        return op, self.number(rng, depth_left - 1, full), second

    def system_number(self, rng):
        fields = self.probe.system_fields
        if fields and rng.random() < 0.6:
            return "s", str(rng.choice(fields))
        return str(rng.choice(list(REDUCE))), ("a", str(rng.choice(self.probe.asset_fields)))

    def comparison(self, rng, node):
        bounds = self.probe.bounds(node)
        if bounds is None:
            return self.simple_truth(rng)
        return ("above" if rng.random() < 0.65 else "below"), node, _draw(rng, bounds)

    def simple_truth(self, rng):
        u = rng.random()
        if self.probe.flags and u < 0.2:
            key, value = self.probe.flags[int(rng.integers(len(self.probe.flags)))]
            return "is", key, value
        if u < 0.3:
            return "every", _draw(rng, (1, self.probe.horizon, "int"))
        if u < 0.45 and self.probe.system_fields:
            return self.comparison(rng, ("s", str(rng.choice(self.probe.system_fields))))
        return self.comparison(rng, ("a", str(rng.choice(self.probe.asset_fields))))

    def truth(self, rng, depth_left: int, full: bool = False):
        if depth_left <= 1 or (not full and rng.random() < 0.3):
            return self.simple_truth(rng)
        op = str(rng.choice(["and", "or", "top", "compare", "greater", "not"], p=[0.38, 0.2, 0.2, 0.12, 0.05, 0.05]))
        if op in ("and", "or"):
            return op, self.truth(rng, depth_left - 1, full), self.truth(rng, depth_left - 1, full)
        if op == "top":
            mask = self.truth(rng, depth_left - 1, full) if rng.random() < 0.5 else None
            return "top", self.number(rng, depth_left - 1), _draw(rng, (1, max(self.probe.n, 2), "int")), mask
        if op == "compare":
            return self.comparison(rng, self.number(rng, depth_left - 1, True))
        if op == "greater":
            return "greater", self.number(rng, depth_left - 1), self.number(rng, depth_left - 1)
        return "not", self.truth(rng, depth_left - 1, full)

    def tree(self, rng, wanted: str, depth_left: int, full: bool = False):
        if wanted == "truth":
            return self.truth(rng, depth_left, full)
        return self.number(rng, depth_left, full) if wanted == "component" else self.system_number(rng)

    def individual(self, rng, depth_left: int, full: bool):
        out = []
        for code in self.slots:
            if code == 0:
                out.append((0, self.number(rng, depth_left, full)))
            elif code in (INSPECT, REPAIR) or rng.random() < 0.5:
                out.append((code, self.truth(rng, depth_left, full)))
            else:
                out.append((code, None))
        return tuple(out)

    # ---------------------------------------------------------------- variation
    def cross(self, rng, first, second):
        slot = int(rng.integers(len(first)))
        if first[slot][1] is None or rng.random() < 0.3:                   # the whole tree of one action
            return first[:slot] + (second[slot],) + first[slot + 1:]
        places = positions(first[slot][1])
        path, wanted = places[int(rng.integers(len(places)))]
        pool = [subtree(tree, p) for _, tree in second if tree is not None for p, k in positions(tree) if k == wanted]
        if not pool:
            return first
        new = replaced(first[slot][1], path, pool[int(rng.integers(len(pool)))])
        return first[:slot] + ((first[slot][0], new),) + first[slot + 1:]

    def mutate(self, rng, parent):
        slot = int(rng.integers(len(parent)))
        code, tree = parent[slot]
        if tree is None:
            new = self.truth(rng, self.config.mutation_depth)
        elif code not in (0, INSPECT, REPAIR) and rng.random() < 0.15:
            new = None
        else:
            places = positions(tree)
            path, wanted = places[int(rng.integers(len(places)))]
            new = replaced(tree, path, self.tree(rng, wanted, int(rng.integers(1, self.config.mutation_depth + 1))))
        return parent[:slot] + ((code, new),) + parent[slot + 1:]


def _draw(rng, bounds):
    low, high, scale = bounds
    if scale == "int":
        return int(rng.integers(low, high + 1))
    if scale == "log":
        return _round(low * (high / low) ** rng.random())
    return _round(low + (high - low) * rng.random())


# ------------------------------------------------------------------------------------------ translation
class Translation:
    """Program text of an individual. ``values`` replaces the constants by name (tuned values)."""

    def __init__(self, individual, probe: Probe, values: dict | None = None):
        self.probe, self.values = probe, values or {}
        self.entries: list[str] = []
        self.fields: dict = {}
        self.counts: dict = {}
        lines, slots = [], []
        for code, tree in individual:
            if tree is None:
                slots.append((code, None))
                continue
            text, tree = self.express(tree)
            slots.append((code, tree))
            lines.append((code, _outer(text)))
        self.individual = tuple(slots)
        shape = "pf" if "pf" in probe.all_assets else probe.all_assets[0]
        self.fields.setdefault(("a", shape))
        body = [f'{name} = {"assets" if table == "a" else "system"}["{name}"]' for table, name in self.fields]
        body.append(f"action = np.full({shape}.shape, NO_ACTION)")
        priority = shape
        for code, text in lines:
            if code == 0:
                priority = text
                continue
            name, constant = ACTION_TEXT[code]
            body += [f"{name} = {text}", f"action = np.where({name}, {constant}, action)"]
        self.text = ("PARAMS = {" + "".join(f"\n    {e}," for e in self.entries) + ("\n" if self.entries else "") + "}\n\n"
                     "def policy(assets, system, t, memory, c):\n    " + "\n    ".join(body)
                     + f"\n    return action, {priority}\n")

    def constant(self, base: str, value, bounds) -> tuple[str, float]:
        low, high, scale = bounds
        self.counts[base] = self.counts.get(base, 0) + 1
        name = f"{base}_{self.counts[base]}"
        value = min(max(self.values.get(name, value), low), high)
        value = int(round(value)) if scale == "int" else float(value)
        self.entries.append(f'"{name}": ({value!r}, {low!r}, {high!r}, "{scale}")')
        return f'c["{name}"]', value

    def express(self, node):
        """Text of a tree and the tree with the values that the text holds."""
        op = node[0]
        if op in ("a", "s"):
            self.fields.setdefault(node)
            return node[1], node
        if op == "is":
            self.fields.setdefault(node[1])
            return f"({node[1][1]} == {node[2]})", node
        if op == "every":
            text, value = self.constant("period", node[1], (1, self.probe.horizon, "int"))
            return f"(t % {text} == 0)", (op, value)
        if op in ("above", "below"):
            bounds = self.probe.bounds(node[1])
            if bounds is None:
                raise ProgramError("interface", "a threshold on an expression that does not vary")
            inner, tree = self.express(node[1])
            text, value = self.constant(node[1][1] if node[1][0] in ("a", "s") else "value", node[2], bounds)
            return f"({inner} {'>' if op == 'above' else '<'} {text})", (op, tree, value)
        if op == "top":
            score, tree = self.express(node[1])
            text, value = self.constant("count", node[2], (1, max(self.probe.n, 2), "int"))
            if node[3] is None:
                return f"top({_outer(score)}, {text})", (op, tree, value, None)
            mask, inside = self.express(node[3])
            return f"top({_outer(score)}, {text}, {_outer(mask)})", (op, tree, value, inside)
        parts = [self.express(child) for child in node[1:]]
        texts, trees = [p[0] for p in parts], tuple(p[1] for p in parts)
        if op == "not":
            return f"np.logical_not({_outer(texts[0])})", (op, *trees)
        if op in REDUCE:
            return REDUCE[op].format(_outer(texts[0])), (op, *trees)
        if op in BINARY or op in UNARY:
            return {**BINARY, **UNARY}[op].format(*texts), (op, *trees)
        return f"({texts[0]} {({'and': '&', 'or': '|', 'greater': '>'})[op]} {texts[1]})", (op, *trees)


def _outer(text: str) -> str:
    """Removes one pair of parentheses around the whole expression."""
    if not (text.startswith("(") and text.endswith(")")):
        return text
    level = 0
    for i, char in enumerate(text):
        level += (char == "(") - (char == ")")
        if level == 0 and i < len(text) - 1:
            return text
    return text[1:-1]


# ------------------------------------------------------------------------------------------ initial rules
def initial_individuals(setting, probe: Probe, budget: bool) -> list[tuple[str, tuple]]:
    """The initial rules of the main search as trees: expert heuristic, no action, threshold rule."""
    def rule(priority="pf", **trees):
        known = {"inspect": 1, "repair": 2, "major": 3, "replace": 4}
        slots = {code: None for code in probe.codes}
        slots.update({known[k]: v for k, v in trees.items()})
        return tuple(slots.items()) + (((0, priority),) if budget else ())

    out, x = [], setting.expert_constants
    if setting.family == "road":
        condition = ("a", "cond_mean")
        # the heuristic repairs when the observed class is at least the threshold
        inspect, repair = ("every", int(x["interval"])), ("above", ("a", "obs"), int(x["threshold"]) - 1)
        order = ("a", "length")
        if x.get("top_k"):
            key = x["priority"]
            order = ("a", key.lstrip("-"))
            if key.startswith("-"):
                order = ("neg", order)
            chosen = ("or", ("top", order, int(x["top_k"]), None), ("below", ("s", "steps_until_renewal"), 2))
            inspect, repair = ("and", inspect, chosen), ("and", repair, chosen)
        out.append(("expert_heuristic", rule(order, inspect=inspect, repair=repair)))
        out.append(("no_action", rule(condition)))
        out.append(("threshold", rule(condition, inspect=("above", condition, 0.2), repair=("above", condition, 0.4))))
    elif "last_outcome" in probe.all_assets:
        pf, detected = ("a", "pf"), ("is", ("a", "last_outcome"), 1)
        # the heuristic does not inspect in the first step
        later = ("below", ("s", "steps_left"), probe.horizon)
        due = ("and", ("every", int(x["interval"])), later)
        out.append(("expert_heuristic", rule(pf, inspect=("and", due, ("top", pf, int(x["count"]), None)), repair=detected)))
        out.append(("no_action", rule(pf)))
        out.append(("threshold", rule(pf, inspect=("above", pf, 1e-3), repair=("and", detected, ("above", pf, 1e-3)))))
    else:
        condition = ("a", "cond_mean" if "cond_mean" in probe.asset_fields else probe.asset_fields[0])
        low, high, _ = probe.bounds(condition)
        out.append(("no_action", rule(condition)))
        out.append(("threshold", rule(condition, inspect=("above", condition, low + 0.2 * (high - low)),
                                      repair=("above", condition, low + 0.4 * (high - low)))))
    return out


# ------------------------------------------------------------------------------------------ search
class GPSearch:
    """One run. The result is a function of the configuration, whatever the number of workers is."""

    def __init__(self, config: GPConfig, folder, backend: str = "evoim.backend"):
        from evoim.backend import problem
        from evoim.loop import EvaluationPool
        from evoim.settings import get_setting
        self.config, self.setting = config, get_setting(config.setting)
        self.probe = Probe(environment(problem(config.setting)), seed=config.seed)
        self.spec = {"setting": config.setting, "seed": config.seed, "tuner": True, "feedback_groups": [],
                     "options": config.evaluation}
        recorded = {k: v for k, v in asdict(config).items() if k not in ("workers", "evaluation_timeout_s")}
        self.run_files = BaselineRun(folder, config.setting, config.seed, "gp", config.profile, config.structures,
                                     recorded, resume=True)
        self.pool = EvaluationPool(backend, self.spec, config.workers, config.evaluation_timeout_s)
        self.grammar = Grammar(self.probe, self.pool.describe()["has_budget"], config)
        self.key = zlib.crc32(config.setting.encode())
        self.rng = np.random.default_rng([config.seed, self.key, 3])
        self.seen: set[str] = set()
        self.population: list[tuple[float, int, tuple]] = []             # cost, complexity, individual
        self.used = 0

    def admit(self, individual) -> tuple[tuple, str] | None:
        """The canonical individual and its program, or None when it breaks a limit or is known."""
        individual = tuple((code, canonical(tree)) for code, tree in individual)
        if any(tree is not None and depth(tree) > self.config.max_depth for _, tree in individual):
            return None
        try:
            translation = Translation(individual, self.probe)
            text = load_program(translation.text).render()
        except ProgramError:
            return None
        key = structure_key(text)
        if key in self.seen:
            return None
        self.seen.add(key)
        return translation.individual, text

    def new_random(self, number: int):
        low, high = self.config.init_depth
        for trial in range(MAX_TRIALS):
            found = self.admit(self.grammar.individual(self.rng, low + (number + trial) % (high - low + 1), number % 2 == 0))
            if found:
                return found, "random", []
        raise RuntimeError("no new random structure was found")

    def new_offspring(self):
        for _ in range(MAX_TRIALS):
            first, second = self.select(), self.select()
            if self.rng.random() < self.config.crossover:
                child, task, parents = self.grammar.cross(self.rng, first[2], second[2]), "crossover", [first, second]
            else:
                child, task, parents = self.grammar.mutate(self.rng, first[2]), "mutation", [first]
            found = self.admit(child)
            if found:
                return found, task, [p[3] for p in parents]
        return self.new_random(0)

    def select(self):
        picks = self.rng.integers(len(self.population), size=self.config.tournament)
        return min((self.population[int(i)] for i in picks), key=lambda p: p[:2])

    def evaluate(self, candidates: list, initial: bool = False) -> list:
        """Runs the cascade on (name, individual, text, task, parents) and returns members of the population."""
        earlier = {r["program_id"]: r for r in self.run_files.earlier}
        jobs = []
        for position, (name, individual, text, task_name, parents) in enumerate(candidates):
            record = self.run_files.record(iteration=0 if initial else self.used + position + 1, program_id=name,
                                           kind="initial" if initial else "new", task=task_name, parent_ids=parents,
                                           program_text=text)
            seed = np.random.SeedSequence([self.config.seed, self.key, record["iteration"], position, 7])
            task = {"program": text, "parent_constants": None, "seed": int(seed.generate_state(1)[0] >> 1),
                    "initial": True}
            known = earlier.get(name)
            if known and structure_key(known["program_text"]) != structure_key(text):
                raise ValueError(f"the log does not reproduce the run at {name}; use a new run folder")
            jobs.append((record, individual, text, task, known, None if known else self.pool.submit(task)))
        members = []
        for record, individual, text, task, known, job in jobs:
            if known:
                record = known
            else:
                program = load_program(text)
                record.update(constants_before=program.constants, complexity=program.complexity,
                              logic_lines=program.logic_lines)
                try:
                    result = job.result()
                    result["simulated_episodes"] = simulated_episodes(self.spec, task, result)
                    fill(record, result)
                    record["feedback_text"] = ""
                except ProgramError as error:
                    record.update(valid=False, violation=str(error), violation_kind=error.kind)
            self.run_files.add(record, write=not known)
            if record["valid"] and record["stage3_cost"] is not None:
                tuned = Translation(individual, self.probe, record["constants_after"]).individual
                members.append((record["stage3_cost"], record["complexity"], tuned, record["program_id"]))
        self.used += 0 if initial else len(candidates)
        return members

    def run(self) -> dict:
        c = self.config
        try:
            initial = []
            for name, individual in initial_individuals(self.setting, self.probe, self.grammar.budget):
                tree, text = self.admit(individual)
                initial.append((f"initial_{name}", tree, text, "", []))
            self.population = self.evaluate(initial, initial=True)
            generation = 0
            while self.used < c.structures:
                batch = []
                for j in range(min(c.population, c.structures - self.used)):
                    (tree, text), task, parents = self.new_random(j) if generation == 0 else self.new_offspring()
                    batch.append((f"g{self.used + j + 1:04d}", tree, text, task, parents))
                new = self.evaluate(batch)
                keep = self.population if generation == 0 else sorted(self.population, key=lambda p: p[:2])[:c.elites]
                self.population = keep + new
                generation += 1
        except BaseException:
            self.run_files.close("stopped", self.used)
            raise
        finally:
            self.pool.close()
        return self.run_files.close("finished", self.used, generations=generation)
