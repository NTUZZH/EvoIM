"""Checks of a reported rule, rule selection, outcome classes and the paired bootstrap.

Determinism, monotonicity, sensitivity, logic of the written rule (``check_logic``), selection (front over cost and complexity,
choice of the reported rule), and statistics (intervals, outcome classes, paired comparison).
The static check of the interface is ``evoim.program.load_program``.
"""

from __future__ import annotations

import ast
import copy
import math
from dataclasses import dataclass, field

import numpy as np

from evoim.envs.base import BatchEnv
from evoim.evaluator import Rule, check_output, evaluate, inner_blocks, standard_error
from evoim.program import Program, ProgramError, load_program
from evoim.sandbox import Limits

SELECTION_MARGIN = 0.01          # the reported rule costs at most this share more than the cheapest rule
EQUAL_MARGIN, CLOSE_MARGIN = 0.02, 0.05
RESAMPLES = 10_000
PROBE_EPISODES = 200             # episodes of the first, short comparison in the logic check
NO_EFFECT = 1e-3                 # relative change of the mean cost below which a condition counts as without effect
ORDER_Z = 3.0                    # standard errors from which a change of the mean cost by a new order counts
CONSTANT_POINTS = 5              # values between the bounds, both bounds included
SAME_COST = 1e-9                 # relative difference of the cost of one episode that counts as equal
SAME_VALUE = 1e-11               # relative difference of two feature values that counts as a tie


# ------------------------------------------------------------------------------------------ determinism
def check_determinism(program: Program | str, constants: dict | None, env: BatchEnv, episodes: int = 200) -> dict:
    """Same inputs give the same decisions, also when a few of the episodes are simulated on their own."""
    program = load_program(program) if isinstance(program, str) else program

    def decisions(count, first=0):
        rule = Rule(program, constants)
        env.reset(count, "score", first)
        out = []
        while not env.done:
            assets, system = env.features()
            action, priority = check_output(rule(assets, system, env.t), env)
            env.step(action, priority)
            out.append((action.copy(), np.array(priority, dtype=float)))
        return out

    first, second = decisions(episodes), decisions(episodes)
    repeat = all(np.array_equal(a, b) for x, y in zip(first, second) for a, b in zip(x, y))
    separate = all(np.array_equal(a[start:start + count], b) for start, count in inner_blocks(episodes)
                   for x, y in zip(first, decisions(count, start)) for a, b in zip(x, y))
    return {"passed": repeat and separate, "repeatable": repeat, "episodes_independent": separate,
            "episodes": episodes}


# ------------------------------------------------------------------------------------------ monotonicity
@dataclass
class MonotonicityResult:
    """Share of the situations in which a higher failure belief leads to a weaker action."""

    situations: int                  # situations with a raised belief
    violations: int                  # situations with a weaker action
    stronger: int                    # situations with a stronger action
    fields: tuple                    # features that were raised together
    applicable: bool                 # False when the rule reads none of these features
    examples: list = field(default_factory=list)

    @property
    def share(self) -> float:
        return self.violations / self.situations if self.situations else 0.0


def check_monotonicity(program: Program | str, constants: dict | None, env: BatchEnv, situations: int = 10_000,
                       fields: tuple = ("pf",), stream: str = "score", seed: int = 0) -> MonotonicityResult:
    """Raise the failure belief of one component and compare the requested action with the original one.

    The situations come from a simulation of the rule: at every step of every episode one component is drawn.
    Its failure belief ``pf`` is raised to ``pf + s (1 - pf)``. In one half of the situations the new belief
    is uniform between ``pf`` and 1, in the other half it is ``pf`` times a factor that is log-uniform
    between 1 and 1000 (at most 1). Every further feature of ``fields`` is raised by the same share ``s``.
    All other inputs, the memory of the rule included, stay as they are. The action order is
    no action < inspect < repair < major repair < replace.
    """
    program = load_program(program) if isinstance(program, str) else program
    rng = np.random.default_rng(seed)
    rule, probe = Rule(program, constants), Rule(program, constants)
    episodes = math.ceil(situations / env.horizon)
    rows = np.arange(episodes)
    result = MonotonicityResult(0, 0, 0, tuple(fields), any(name in program.asset_fields for name in fields))
    block = 0
    while result.situations < situations:
        if block == 0 or env.done:
            env.reset(episodes, stream, block * episodes)
            rule.start()
            block += 1
        t = env.t
        assets, system = env.features()
        if "pf" not in assets:
            raise ValueError(f"{env.name} has no failure belief")
        table = {name: np.array(assets[name]) for name in program.asset_fields | {"pf"} if name in assets}
        system = {name: system[name] for name in program.system_fields if name in system}
        memory = copy.deepcopy(rule.memory)
        action, priority = check_output(rule(table, system, t), env)

        i = rng.integers(0, env.n, episodes)
        old = table["pf"][rows, i]
        new = np.where((rng.random(episodes) < 0.5) | (old <= 0.0), old + (1.0 - old) * rng.random(episodes),
                       np.minimum(1.0, old * 10.0 ** (3.0 * rng.random(episodes))))
        share = np.where(old < 1.0, (new - old) / np.maximum(1.0 - old, 1e-300), 0.0)
        raised = dict(table)
        for name in fields:
            if name in table:
                raised[name] = table[name].astype(float)
                x = raised[name][rows, i]
                raised[name][rows, i] = x + share * (1.0 - x)
        probe.memory = memory
        changed, _ = check_output(probe(raised, system, t), env)

        use = np.flatnonzero(share > 0)[:situations - result.situations]     # a belief of 1 cannot be raised
        before, after = action[rows, i], changed[rows, i]
        result.situations += use.size
        result.stronger += int((after[use] > before[use]).sum())
        bad = use[after[use] < before[use]]
        result.violations += bad.size
        for e in bad[:3 - len(result.examples)]:
            result.examples.append(
                {"step": t, "component": int(i[e]), "pf": float(old[e]), "raised_pf": float(new[e]),
                 "action": int(before[e]), "action_after": int(after[e])})
        env.step(action, priority)
    return result


# ------------------------------------------------------------------------------------------ sensitivity
def check_sensitivity(program: Program | str, constants: dict | None, env: BatchEnv, episodes: int = 2000,
                      change: float = 0.2, stream: str = "score") -> list[dict]:
    """Cost when one constant at a time is changed by ``-change`` and ``+change``, on the same episodes.

    An integer constant moves by at least 1. A changed value stays inside the bounds of the constant; when it
    then equals the tuned value, the row has no cost and states the reason.
    """
    program = load_program(program) if isinstance(program, str) else program
    tuned = program.clean_constants(constants)
    base = evaluate(program, tuned, env, episodes, stream).cost
    rows = []
    for name, p in program.params.items():
        for sign in (-1, 1):
            move = sign * change * abs(tuned[name])
            if p.scale == "int":
                move = sign * max(1, round(abs(move)))
            value = p.clean(tuned[name] + move)
            row = {"constant": name, "change": sign * change, "tuned": tuned[name], "value": value,
                   "cost": None, "relative_change": None, "relative_se": None, "note": ""}
            if value == tuned[name]:
                row["note"] = "at the bound of the constant" if tuned[name] else "the tuned value is 0"
            else:
                try:
                    cost = evaluate(program, {**tuned, name: value}, env, episodes, stream).cost
                    row.update(cost=float(cost.mean()), relative_change=float((cost - base).mean() / base.mean()),
                               relative_se=float(standard_error(cost - base) / base.mean()))
                except ProgramError as err:
                    row["note"] = err.message
            rows.append(row)
    return rows


# ------------------------------------------------------------------------------------------ logic of the rule
class _Conditions(ast.NodeTransformer):
    """Wraps every condition of a rule in a call of ``_note(number, value)``.

    Conditions are comparisons and their combinations with ``and``, ``or``, ``&``, ``|`` and the logical functions
    of numpy. Parts have lower numbers than the combination that contains them; ``items`` holds the text, the line and
    the number of the first part. The name ``_note`` cannot occur in a rule, because names with an underscore at the
    start are refused.
    """

    def __init__(self):
        self.items: list[tuple] = []

    def generic_visit(self, node):
        condition = isinstance(node, (ast.Compare, ast.BoolOp)) \
            or isinstance(node, ast.BinOp) and isinstance(node.op, (ast.BitAnd, ast.BitOr)) \
            or isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
            and node.func.attr in ("logical_and", "logical_or")
        text, start = ast.unparse(node) if condition else "", len(self.items)
        super().generic_visit(node)
        if not condition:
            return node
        self.items.append((text, node.lineno, start))
        call = ast.Call(ast.Name("_note", ast.Load()), [ast.Constant(len(self.items) - 1), node], [])
        return ast.fix_missing_locations(ast.copy_location(call, node))


class _Observed(Rule):
    """A rule that counts how often its conditions hold, or in which one condition has a fixed value."""

    def __init__(self, program: Program, constants: dict | None, limits: Limits | None = None):
        super().__init__(program, constants, limits)
        wrapper = _Conditions()
        tree = wrapper.visit(copy.deepcopy(program._tree))
        self.items = wrapper.items
        self.true, self.total = np.zeros((2, len(self.items)), dtype=np.int64)
        self.fixed: tuple[int, bool] | None = None
        self._policy = program.build(tree, {"_note": self._note})

    def _note(self, number, value):
        array = isinstance(value, np.ndarray)
        if array and value.dtype != np.bool_ or not array and not isinstance(value, (bool, np.bool_)):
            return value                                     # & and | of integers are not conditions
        if self.fixed is None:
            self.true[number] += int(np.count_nonzero(value))
            self.total[number] += value.size if array else 1
        elif self.fixed[0] == number:
            return np.full(value.shape, self.fixed[1]) if array else self.fixed[1]
        return value


def _tie_values(x: np.ndarray) -> np.ndarray:
    """Give one value to the entries of a row that differ by rounding only."""
    order = np.argsort(x, axis=1, kind="stable")
    y = np.take_along_axis(x, order, axis=1)
    new = np.ones(y.shape, dtype=bool)
    new[:, 1:] = np.diff(y, axis=1) > SAME_VALUE * np.abs(y[:, 1:])
    first = np.maximum.accumulate(np.where(new, np.arange(y.shape[1]), 0), axis=1)
    out = np.empty_like(y)
    np.put_along_axis(out, order, np.take_along_axis(y, first, axis=1), axis=1)
    return out


class _Relabeled(Rule):
    """The same rule for a system whose components are numbered in another, random order in every episode.

    The rule sees the columns of ``assets`` in the new order, and its decision is brought back to the old one. Equal
    priorities are served in the new order as well. Features that differ by rounding only become equal, because
    otherwise the order of equal components would hide in the last digit.
    """

    def __init__(self, program: Program, constants: dict | None, limits: Limits | None = None, seed: int = 0):
        self.rng, self.order = np.random.default_rng(seed), None
        super().__init__(program, constants, limits)

    def start(self):
        super().start()
        self.order = None

    def __call__(self, assets, system, t):
        tables = {k: np.asarray(assets[k]) for k in self.program.asset_fields if k in assets}
        if self.order is None:
            shape = np.shape(assets[next(iter(assets))])
            self.order = np.argsort(self.rng.random(shape), axis=1)
            self.back = np.argsort(self.order, axis=1)
        seen = {k: np.take_along_axis(_tie_values(x) if x.dtype.kind == "f" else x, self.order, axis=1)
                for k, x in tables.items()}
        out = super().__call__(_Named(seen, assets), system, t)
        if out is None or any(np.shape(x) != self.order.shape for x in out):
            return out                                       # refused by the check of the output
        action, priority = out
        if "budget_remaining" in system:
            served = np.argsort(-priority.astype(float), axis=1, kind="stable")
            priority = np.empty(served.shape)
            np.put_along_axis(priority, served, np.arange(served.shape[1], 0, -1, dtype=float)[None], axis=1)
        return tuple(np.take_along_axis(x, self.back, axis=1) for x in (action, priority))


class _Named(dict):
    """Reordered features; the names of all features stay known for the messages about missing ones."""

    def __init__(self, values: dict, assets):
        super().__init__(values)
        self._names = list(assets)

    def __iter__(self):
        return iter(self._names)


def _compare(cost: np.ndarray, base: np.ndarray) -> dict:
    """Paired comparison with the original rule: changed episodes and the relative change of the mean cost."""
    gap, scale = cost - base, abs(float(base.mean())) or 1.0
    return {"episodes_changed": int((np.abs(gap) > SAME_COST * np.maximum(np.abs(base), 1e-300)).sum()),
            "relative_change": float(gap.mean()) / scale, "relative_se": standard_error(gap) / scale}


def check_logic(program: Program | str, constants: dict | None, env: BatchEnv, episodes: int = 2000,
                stream: str = "score", first: int = 0, seed: int = 0, limits: Limits | None = None) -> dict:
    """Parts of a rule that do not do what the text says, on ``episodes`` episodes of a stream.

    Conditions
        ``always`` and ``never``: a condition with the same value for every component, step and episode.
        ``no_effect``: a condition that varies, but the mean cost changes by less than 0.1% when the condition always has
        its more frequent value.
        Of a combination and its parts, the smallest constant part and the largest combination without effect are listed.
    Constants
        ``unused_constant``: the cost of no episode changes when the constant takes other values between its bounds
        (``CONSTANT_POINTS`` values spread over its scale, all other constants unchanged). A combination of constants
        and values between these points are not examined.
    Order of the components
        ``order_dependent``: the mean cost changes by at least ``ORDER_Z`` paired standard errors when the components of
        every episode are numbered at random. The rule then uses the position of a component, mostly through ties in
        ``top``, in a sort or in the priority. ``order_in_episodes``: single episodes change, but no change of the mean
        is shown. This is expected when a rule chooses among components that are equal in every respect.

    The result holds only plain values: ``flags`` (kind, text and numbers), the figures of all ``conditions`` and
    ``constants``, and ``order``. The flags describe the rule; they are not a reason to reject it.
    """
    program = load_program(program) if isinstance(program, str) else program
    tuned = program.clean_constants(constants)
    probe = min(PROBE_EPISODES, episodes)
    run = lambda rule, count=episodes: evaluate(rule, None, env, count, stream, first).cost
    observed = _Observed(program, tuned, limits)
    base = run(observed)
    flags, conditions, found = [], [], {}

    def flag(kind, text, **numbers):
        flags.append({"kind": kind, "text": text, **numbers})

    def drop_parts(start, end):
        """A combination that is flagged says more than its parts without effect."""
        for i in range(start, end):
            if found.get(i, ("",))[0] == "no_effect":
                del found[i]

    for j, (text, line, start) in enumerate(observed.items):
        true, total = int(observed.true[j]), int(observed.total[j])
        entry = {"condition": text, "line": line, "true": true, "total": total}
        conditions.append(entry)
        if total == 0:
            entry["note"] = "not evaluated, or not a true/false value"
            continue
        if true in (0, total):
            kind = "always" if true else "never"
            if not any(found.get(i, ("no_effect",))[0] != "no_effect" for i in range(start, j)):
                drop_parts(start, j)
                found[j] = (kind, f"line {line}: the condition `{text}` {kind} holds")
            continue
        observed.fixed = j, 2 * true > total
        try:
            entry.update(_compare(run(observed), base))
        except ProgramError as err:                          # the fixed value makes the rule fail, so it matters
            entry["note"] = err.message
            continue
        finally:
            observed.fixed = None
        if abs(entry["relative_change"]) < NO_EFFECT:
            drop_parts(start, j)
            found[j] = ("no_effect", f"line {line}: the condition `{text}` holds in {100 * true / total:.3g}% of the "
                        f"cases; when it {'always' if 2 * true > total else 'never'} holds, the mean cost changes by "
                        f"{100 * entry['relative_change']:+.2g}%")
    for j, (kind, text) in found.items():
        flag(kind, text, condition=j)

    rows = []
    for name, p in program.params.items():
        values = list(dict.fromkeys(p.from_unit(u) for u in np.linspace(0.0, 1.0, CONSTANT_POINTS)))
        values = [v for v in values if v != tuned[name]]
        effect = None
        for count in dict.fromkeys((probe, episodes)):       # most constants show an effect in the short comparison
            for value in values:
                try:
                    cost = run(Rule(program, {**tuned, name: value}, limits), count)
                except ProgramError:
                    effect = value
                else:
                    effect = value if _compare(cost, base[:count])["episodes_changed"] else None
                if effect is not None:
                    break
            if effect is not None:
                break
        rows.append({"constant": name, "tuned": tuned[name], "tried": values, "first_value_with_effect": effect})
        if effect is None:
            flag("unused_constant", f"the constant {name} has no effect on the cost ({len(values)} other values between "
                 f"{p.low:g} and {p.high:g})", constant=name)

    order = _compare(run(_Relabeled(program, tuned, limits, seed)), base)
    if order["episodes_changed"]:
        share = 100 * order["episodes_changed"] / episodes
        size = f"{100 * order['relative_change']:+.2g}% (standard error {100 * order['relative_se']:.2g}%)"
        if abs(order["relative_change"]) >= ORDER_Z * order["relative_se"]:
            flag("order_dependent", "the cost depends on the numbering of the components: a random numbering changes the "
                 f"mean cost by {size} and the cost of {share:.3g}% of the episodes")
        else:
            flag("order_in_episodes", f"a random numbering of the components changes the cost of {share:.3g}% of the "
                 f"episodes; the change of the mean cost is {size}")
    return {"stream": stream, "first": first, "episodes": episodes, "cost": float(base.mean()),
            "cost_se": standard_error(base), "constants_used": tuned, "flags": flags, "conditions": conditions,
            "constants": rows, "order": order}


# ------------------------------------------------------------------------------------------ rule selection
def pareto_front(rules: list, cost=lambda r: r["cost"], complexity=lambda r: r["complexity"]) -> list:
    """Rules that no other rule beats in both cost and complexity, ordered by complexity.

    Of several rules with the same cost and complexity the first one is kept.
    """
    front, best = [], math.inf
    for r in sorted(rules, key=lambda r: (complexity(r), cost(r))):
        if cost(r) < best:
            front.append(r)
            best = cost(r)
    return front


def select_rule(rules: list, margin: float = SELECTION_MARGIN, cost=lambda r: r["cost"],
                complexity=lambda r: r["complexity"]):
    """Rule with the lowest complexity among those whose cost is within ``margin`` of the lowest cost."""
    if not rules:
        raise ValueError("no rules to select from")
    limit = min(cost(r) for r in rules) * (1.0 + margin)
    return min((r for r in rules if cost(r) <= limit), key=lambda r: (complexity(r), cost(r)))


# ------------------------------------------------------------------------------------------ statistics
def outcome_class(cost: float, interval: tuple, reference: float, reference_interval: tuple) -> str:
    """Class of the outcome for a rule against a reference (costs, lower is better).

    "equal": within 2%, or the intervals overlap. Otherwise "better" (lower by more than 2%),
    "within 5%" (higher by 2% to 5%) or "worse" (higher by more than 5%).
    """
    relative = (cost - reference) / reference
    overlap = interval[0] <= reference_interval[1] and reference_interval[0] <= interval[1]
    if abs(relative) <= EQUAL_MARGIN or overlap:
        return "equal"
    if relative < 0:
        return "better"
    return "within 5%" if relative <= CLOSE_MARGIN else "worse"


def _bootstrap_means(x: np.ndarray, resamples: int, seed: int, block: int = 100) -> np.ndarray:
    """Means of resamples of the episodes, drawn with replacement."""
    rng = np.random.default_rng(seed)
    out = np.empty(resamples)
    for start in range(0, resamples, block):
        count = min(block, resamples - start)
        out[start:start + count] = x[rng.integers(0, x.size, (count, x.size))].mean(axis=1)
    return out


def bootstrap_interval(cost, resamples: int = RESAMPLES, level: float = 0.95, seed: int = 0) -> tuple:
    """Percentile interval of the mean episode cost."""
    means = _bootstrap_means(np.asarray(cost, dtype=float), resamples, seed)
    low, high = np.quantile(means, [(1.0 - level) / 2.0, (1.0 + level) / 2.0])
    return float(low), float(high)


def paired_bootstrap(cost, reference, resamples: int = RESAMPLES, level: float = 0.95, seed: int = 0) -> dict:
    """Mean difference ``cost - reference`` on common episodes with its interval and a two-sided p-value.

    The p-value comes from the resampled differences after centring them at zero; it is at least
    ``1 / (resamples + 1)``.
    """
    cost, reference = np.asarray(cost, dtype=float), np.asarray(reference, dtype=float)
    if cost.shape != reference.shape or cost.ndim != 1:
        raise ValueError("a paired comparison needs the same episodes for both rules")
    difference = cost - reference
    mean = float(difference.mean())
    means = _bootstrap_means(difference, resamples, seed)
    low, high = np.quantile(means, [(1.0 - level) / 2.0, (1.0 + level) / 2.0])
    extreme = int((np.abs(means - mean) >= abs(mean)).sum()) if mean != 0 else resamples
    return {"difference": mean, "se": standard_error(difference), "low": float(low), "high": float(high),
            "p_value": (extreme + 1) / (resamples + 1), "relative": mean / float(reference.mean()),
            "episodes": int(cost.size)}
