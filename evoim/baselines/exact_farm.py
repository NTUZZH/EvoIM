"""Optimal cost of the official wind farm environment without campaign cost.

A farm without campaign cost is a set of turbines that share nothing, and the cost of the farm is the sum of the
costs of its turbines. The optimal cost of ``N`` turbines is therefore ``N`` times the optimal cost of one turbine.
With campaign cost, a step with a campaign costs 5 for the farm, which is at least the sum of 5 / N over the turbines
that take part, so that ``N`` times the optimal cost of one turbine with the campaign cost 5 / N is a lower bound.

One turbine
-----------
The state is the pair of beliefs of the two controllable levels and the step ``t``. The belief of a level is a
function of its history since the last repair, a sequence of "not inspected", "no detection" and "detection". The
recursion runs over the complete tree of the histories of level 0, at most 3 ** 19. For level 1 it follows a chosen
set of histories, described by ``follow``: the action number j + 1 on level 1 (inspection or repair) is followed if it
takes place at a step ``t <= follow[j]``. Two numbers result:

* ``upper``: the minimum over the policies that stay inside the set. It is the exact expected cost of a policy, hence
  an upper bound of the optimal cost. ``untouched`` is the same for the policies that never act on level 1.
* ``lower``: the same recursion with all actions allowed. An action that leaves the set is followed by a lower bound
  of the remaining cost. The result is a lower bound of the optimal cost.

If both numbers agree, the value is the optimal cost. Nothing is sampled or interpolated; the numbers are exact up to
rounding. The cost of the benchmark is not linear in the belief (the risk part of a step is the new failure
probability when it falls and its increase otherwise), so the bounds of point-based solvers do not apply to it.

Lower bound after leaving the set
---------------------------------
Let p0, p1 be the failure probabilities of the two levels now and q0, q1 those after the step without repair, s2 and s2'
the survival probabilities of the uncontrolled level now and after the step, X = 1 - (1 - p0) (1 - p1) s2 the failure
probability of the turbine and X0 = 1 - (1 - p0) s2 <= X. Risk parts are given without the factor 1,000.

* No action: the risk part is at least (1 - p1) A with A = (1 - p0) s2 - (1 - q0) s2'. For every a >= 0 this is at
  least min(A, a) - a p1.
* Inspection of level 0 alone: the new value is M = 1 - (1 - q0) ** 3. The risk part is M if X0 > M, because then
  X > M. Otherwise it is at least max(M - X, 0), and X <= X0 + p1, so that it is at least a (M - X0) - a p1 for every
  a in [0, 1].
* Repair of level 0 alone: at least min(max((1 - p0) s2 - s2', 0), a) - a p1.
* Any action on level 1: at least 0, at the cost of the action.

The terms without p1 define a recursion over level 0 alone (``free``). The terms a p1 are subtracted: the expected
value of p1 in a later step is at most the failure probability of the untouched level, starting from the belief at
hand, plus the part of components put in place later. That part is covered by the repair cost of level 1, which exceeds
the inspection cost that the recursion charges; ``_check_repair`` verifies this for the chosen numbers a. The bound
holds for every sequence of numbers a, one per step, and the largest value over a family of sequences is used.

``tests/test_baselines_classic_exact.py`` compares both numbers with a direct enumeration for short horizons.
"""
from __future__ import annotations

from dataclasses import dataclass

import numba as nb
import numpy as np

from evoim.envs._beliefs import FAST, MIN_DETECTION, DamageModel
from evoim.envs.owf import CAMPAIGN_COST, FAILURE_COST, HORIZON, REPAIR_COST, fixed_level, load_model
from evoim.envs.struct import DISCOUNT

NEVER = 1e30


@dataclass(frozen=True)
class TurbineCosts:
    """Costs of one single-turbine problem; ``campaign`` is the share of the campaign cost of this turbine."""

    inspect0: float
    inspect1: float
    campaign: float


def turbine_costs(turbines: int, campaign_cost: bool) -> TurbineCosts:
    """Problem of one turbine whose optimal cost, times the number of turbines, bounds the farm from below."""
    return TurbineCosts(0.2, 1.0, CAMPAIGN_COST / turbines) if campaign_cost else TurbineCosts(1.0, 4.0, 0.0)


# ------------------------------------------------------------------------------------------ level 1
class Histories:
    """Followed histories of level 1 with their quantities, one table per step."""

    def __init__(self, model: DamageModel, horizon: int, follow: tuple):
        P, O0, O1, new = model.transition[1], model.no_detection[1], model.detection[1], model.initial[1]
        self.beliefs, self.child, self.numbers = [[(new, 0, 0)]], [], []
        for t in range(horizon):
            nodes, index, child, numbers = [], {}, [], []

            def node(b, age, acts):
                key = age, acts, np.round(b, 14).tobytes()
                if key not in index:
                    index[key] = len(nodes)
                    nodes.append((b, age, acts))
                return index[key]

            for b, age, acts in self.beliefs[-1]:
                q = P[age].T @ b
                detect = max(0.0, 1.0 - q @ O0)
                links = [node(q, age + 1, acts), -1, -1, -1]
                if acts < len(follow) and t <= follow[acts]:
                    links[1:] = [node(q * O0 / (q @ O0), age + 1, acts + 1), node(q * O1 / (q @ O1), age + 1, acts + 1),
                                 node(new, 0, acts + 1)]
                child.append(links)
                numbers.append((b[-1], q[-1], detect if detect >= MIN_DETECTION else 0.0))
            self.beliefs.append(nodes)
            self.child.append(child)
            self.numbers.append(numbers)
        self.count = np.array([len(x) for x in self.numbers])
        width = self.count.max()
        self.table = np.zeros((horizon, 3, width))                     # p1, q1, detection probability
        self.links = np.full((horizon, 4, width), -1, dtype=np.int64)  # none, no detection, detection, repair
        for t in range(horizon):
            self.table[t, :, :self.count[t]] = np.array(self.numbers[t]).T
            self.links[t, :, :self.count[t]] = np.array(self.child[t]).T


def untouched_path(P, b, age: int, steps: int) -> np.ndarray:
    """Failure probabilities of a level now and after 1 ... steps - 1 further steps without action."""
    out = []
    for j in range(steps):
        out.append(b[-1])
        if j + 1 < steps:
            b = P[age + j].T @ b
    return np.array(out)


def slack_family(horizon: int) -> np.ndarray:
    """Sequences of the numbers a: 1 in the first steps, then falling. All of them give valid bounds."""
    family = []
    for full in (4, 6, 8, 11, 14):
        for tail in ((0.4, 0.2, 0.1, 0.05, 0.02), (0.02,)):
            a = np.full(horizon, 0.01)
            a[:full] = 1.0
            part = a[full:full + len(tail)]
            part[:] = tail[:part.size]
            family.append(a)
    return np.array(family)


# ------------------------------------------------------------------------------------------ level 0
@nb.njit(cache=True, fastmath=FAST, error_model="numpy", inline="always")
def _risk(new, before):
    return FAILURE_COST * (new if new < before else new - before)


@nb.njit(cache=True, fastmath=FAST, error_model="numpy")
def _untouched(p, q, t, path, s2, costs, follow0, follow1, follow2):
    """Best value and action when level 1 is never touched; ``follow`` holds the values of the children."""
    before = 1.0 - (1.0 - p) * (1.0 - path[t]) * s2[t]
    a = _risk(1.0 - (1.0 - q) * (1.0 - path[t + 1]) * s2[t + 1], before) + follow0
    b = costs[0] + costs[2] + _risk(1.0 - (1.0 - q) ** 3, before) + follow1
    c = REPAIR_COST[0] + _risk(1.0 - (1.0 - path[t + 1]) * s2[t + 1], before) + follow2
    if a <= b and a <= c:
        return a, 0
    return (b, 1) if b <= c else (c, 2)


@nb.njit(cache=True, fastmath=FAST, error_model="numpy")
def _free(p, q, t, s2, costs, slack, follow, out):
    """Lower bound for unknown beliefs of level 1; ``follow[action, sequence]`` holds the values of the children."""
    x0, m = 1.0 - (1.0 - p) * s2[t], 1.0 - (1.0 - q) ** 3
    drift = (1.0 - p) * s2[t] - (1.0 - q) * s2[t + 1]
    renew = max((1.0 - p) * s2[t] - s2[t + 1], 0.0)
    for v in range(slack.shape[0]):
        a = slack[v, t]
        none = min(FAILURE_COST * min(drift, a), costs[1] + costs[2]) + follow[0, v]
        seen = costs[0] + costs[2] + min(FAILURE_COST * (m if x0 > m else a * (m - x0)), costs[1]) + follow[1, v]
        new = REPAIR_COST[0] + min(FAILURE_COST * min(renew, a), costs[1] + costs[2]) + follow[2, v]
        out[v] = min(none, min(seen, new))


@nb.njit(cache=True, fastmath=FAST, error_model="numpy")
def _last_step(p, q, s, sn, costs, p1, q1, count, low):
    """Lowest cost of the last step for all followed histories of level 1. All actions are possible; next to an
    inspection of level 1, an action on level 0 changes nothing but its own cost."""
    m = 1.0 - (1.0 - q) ** 3
    u, w = (1.0 - p) * s, (1.0 - q) * sn
    i0, i1, fixed = costs[0] + costs[2], costs[1] + costs[2], REPAIR_COST[1] + costs[2]
    for j in range(count):
        x = 1.0 - u * (1.0 - p1[j])
        none = FAILURE_COST * (1.0 - w * (1.0 - q1[j]) - x)
        seen = i0 + FAILURE_COST * (m if m < x else m - x)
        n1 = 1.0 - (1.0 - q1[j]) ** 3
        other = i1 + FAILURE_COST * (n1 if n1 < x else n1 - x)
        y = 1.0 - (1.0 - q1[j]) * sn
        new = REPAIR_COST[0] + FAILURE_COST * (y if y < x else y - x)
        best = min(min(none, seen), min(other, new))
        r = 1.0 - w
        both = costs[0] + FAILURE_COST * (m if m < x else m - x)
        zero = REPAIR_COST[0] + FAILURE_COST * (1.0 - sn if 1.0 - sn < x else 1.0 - sn - x)
        other = fixed + min(FAILURE_COST * (r if r < x else r - x), min(both, zero))
        low[j] = min(best, other)


@nb.njit(cache=True, fastmath=FAST, error_model="numpy")
def _bound_step(p, q, s, sn, costs, table, links, count, gain, follow, free, low):
    """Lower bound of a step for all followed histories of level 1.

    ``follow[action0, j]`` is the expected discounted value after the action on level 0 when history ``j`` of the
    next step results on level 1, and ``free[action0, v]`` the same for the recursion ``_free``. ``gain[outcome, v, j]``
    is the term that is subtracted when the action on level 1 leaves the followed set.
    """
    p1, q1, d1 = table[0], table[1], table[2]
    m = 1.0 - (1.0 - q) ** 3
    u, w = (1.0 - p) * s, (1.0 - q) * sn
    c0, c1, camp = costs[0], costs[1], costs[2]
    r0, r1 = REPAIR_COST
    for j in range(count):
        x = 1.0 - u * (1.0 - p1[j])
        k = links[0, j]
        y = 1.0 - (1.0 - q1[j]) * sn
        none = FAILURE_COST * (1.0 - w * (1.0 - q1[j]) - x) + follow[0, k]
        seen = c0 + camp + FAILURE_COST * (m if m < x else m - x) + follow[1, k]
        new = r0 + FAILURE_COST * (y if y < x else y - x) + follow[2, k]
        low[j] = min(none, min(seen, new))
    for j in range(count):
        x = 1.0 - u * (1.0 - p1[j])
        n1 = 1.0 - (1.0 - q1[j]) ** 3
        base = c1 + camp + FAILURE_COST * (n1 if n1 < x else n1 - x)
        best = low[j]
        k0, k1, kr = links[1, j], links[2, j], links[3, j]
        d = d1[j]
        if base < best:                                       # inspection of level 1
            for a in range(3):
                add = 0.0 if a == 0 else (c0 if a == 1 else r0)
                if k0 >= 0:
                    f0, f1 = follow[a, k0], follow[a, k1]
                else:
                    f0 = f1 = 0.0
                    for v in range(free.shape[1]):
                        f0 = max(f0, free[a, v] - gain[0, v, j])
                        f1 = max(f1, free[a, v] - gain[1, v, j])
                best = min(best, base + add + (1.0 - d) * f0 + d * f1)
        if r1 + camp < best:                                  # repair of level 1
            for a in range(3):
                add = 0.0 if a == 0 else (c0 if a == 1 else r0)
                if k0 >= 0:
                    f2 = follow[a, kr]
                else:
                    f2 = 0.0
                    for v in range(free.shape[1]):
                        f2 = max(f2, free[a, v] - gain[2, v, j])
                new = 1.0 - w if a == 0 else (m if a == 1 else 1.0 - sn)
                best = min(best, r1 + camp + add + _risk(new, x) + f2)
        low[j] = best


@nb.njit("void(int64, int64, int64, int64, float64[:, :, ::1], float64[:, :, ::1], int64[:, ::1], int64[:, ::1], "
         "float64[:, ::1], float64[:, :, ::1], float64[::1], float64[::1], float64[::1], float64[:, ::1], "
         "float64[:, :, ::1], int64[:, :, ::1], int64[::1], float64[:, :, :, ::1], float64[:, ::1], float64[:, ::1], "
         "float64[:, ::1], float64[:, :, ::1], float64[:, :, ::1], float64[:, :, ::1], float64[:, :, ::1], "
         "float64[:, :, ::1])", cache=True, fastmath=FAST, error_model="numpy")
def _walk(t, age, slot, horizon, B, P, lo, hi, O, last, path, s2, costs, slack, table, links, count, gain, root_plain,
          root_free, root_low, plain, free, low, follow_free, follow_low):
    """Values of the node with belief ``B[age, slot]`` at step ``t`` (t < horizon - 1).

    ``plain[age, slot]`` receives the value with level 1 untouched and the expected numbers of inspections and
    repairs of level 0, ``free`` and ``low`` the two lower bounds. ``last[age]`` holds, per damage state, the
    probability of failure in the step from this age on, alone and times the probabilities of the two outcomes: the
    nodes of the last step are evaluated without forming their beliefs.
    """
    b, S = B[age, slot], B.shape[2]
    child = B[age + 1]
    q = child[0]
    q[:] = 0.0
    for i in range(S):
        x = b[i]
        if x != 0.0:
            for j in range(lo[age, i], hi[age, i]):
                q[j] += x * P[age, i, j]
    clear = seen = 0.0
    for j in range(S):
        clear += q[j] * O[j, 0]
        seen += q[j] * O[j, 1]
    detect = 1.0 - clear if 1.0 - clear >= MIN_DETECTION else 0.0
    slots = 3 if detect > 0.0 else 2
    n = age + 1
    if t == horizon - 2:
        n0 = n1 = n2 = 0.0
        for j in range(S):
            n0 += q[j] * last[n, 0, j]
            n1 += q[j] * last[n, 1, j]
            n2 += q[j] * last[n, 2, j]
        now = (q[S - 1], q[S - 1] * O[S - 1, 0] / clear, q[S - 1] * O[S - 1, 1] / seen)
        then = (n0, n1 / clear, n2 / seen)
        follow_free[n][:] = 0.0
        for c in range(slots):
            value, act = _untouched(now[c], then[c], t + 1, path, s2, costs, 0.0, 0.0, 0.0)
            plain[n, c, 0], plain[n, c, 1], plain[n, c, 2] = value, 1.0 if act == 1 else 0.0, 1.0 if act == 2 else 0.0
            _free(now[c], then[c], t + 1, s2, costs, slack, follow_free[n], free[n, c])
            _last_step(now[c], then[c], s2[t + 1], s2[t + 2], costs, table[t + 1, 0], table[t + 1, 1], count[t + 1],
                       low[n, c])
    else:
        for j in range(S):
            child[1, j] = q[j] * O[j, 0] / clear
            child[2, j] = q[j] * O[j, 1] / seen
        for c in range(slots):
            _walk(t + 1, n, c, horizon, B, P, lo, hi, O, last, path, s2, costs, slack, table, links, count, gain,
                  root_plain, root_free, root_low, plain, free, low, follow_free, follow_low)
    w1, w2 = DISCOUNT * (1.0 - detect), DISCOUNT * detect
    if slots == 2:                                              # the third child does not exist
        plain[n, 2], free[n, 2], low[n, 2] = 0.0, 0.0, 0.0
    ff, fl = follow_free[age], follow_low[age]
    for v in range(slack.shape[0]):
        ff[0, v] = DISCOUNT * free[n, 0, v]
        ff[1, v] = w1 * free[n, 1, v] + w2 * free[n, 2, v]
        ff[2, v] = DISCOUNT * root_free[t + 1, v]
    for j in range(count[t + 1]):
        fl[0, j] = DISCOUNT * low[n, 0, j]
        fl[1, j] = w1 * low[n, 1, j] + w2 * low[n, 2, j]
        fl[2, j] = DISCOUNT * root_low[t + 1, j]
    p, qf = b[S - 1], q[S - 1]
    value, act = _untouched(p, qf, t, path, s2, costs, DISCOUNT * plain[n, 0, 0],
                            w1 * plain[n, 1, 0] + w2 * plain[n, 2, 0], DISCOUNT * root_plain[t + 1, 0])
    plain[age, slot, 0] = value
    for k in (1, 2):
        if act == 0:
            x = plain[n, 0, k]
        elif act == 1:
            x = (1.0 - detect) * plain[n, 1, k] + detect * plain[n, 2, k]
        else:
            x = root_plain[t + 1, k]
        plain[age, slot, k] = x + (1.0 if act == k else 0.0)
    _free(p, qf, t, s2, costs, slack, ff, free[age, slot])
    _bound_step(p, qf, s2[t], s2[t + 1], costs, table[t], links[t], count[t], gain[t], fl, ff, low[age, slot])


@dataclass
class Bounds:
    """Result for one turbine."""

    upper: float                 # exact cost of the best policy that never acts on level 1
    lower: float                 # lower bound over all policies
    inspections: float           # expected number of inspections under that policy
    repairs: float               # expected number of repairs under that policy

    @property
    def gap(self) -> float:
        """Relative distance of the bounds."""
        return self.upper / self.lower - 1.0


class TurbineProblem:
    """Recursion for one turbine from the last step to step 0.

    ``values`` maps a step to the bounds for a turbine whose level 0 is new at that step and whose level 1 has never
    been touched. The computing time grows by a factor of three per step.
    """

    def __init__(self, costs: TurbineCosts, follow: tuple = (), horizon: int = HORIZON,
                 model: DamageModel | None = None, slack: np.ndarray | None = None):
        self.model = model = model or load_model()
        if not all(np.array_equal(model.initial[k], model.repaired[k]) for k in (0, 1)):
            raise ValueError("the recursion needs repairs that restore the initial belief")
        if model.initial[0][-1] > 0 or model.initial[1][-1] > 0:
            raise ValueError("the recursion needs new components without failure probability")
        self.horizon, self.kernel = horizon, model.kernel()
        self.costs = np.array([costs.inspect0, costs.inspect1, costs.campaign])
        self.histories = Histories(model, horizon, follow)
        P1 = model.transition[1]
        self.path = untouched_path(P1, model.initial[1], 0, horizon + 1)
        self.s2 = 1.0 - fixed_level(model)[:horizon + 1]
        slack = slack_family(horizon) if slack is None else np.asarray(slack, dtype=float)
        self.slack = np.ascontiguousarray(slack[[self._check_repair(a) for a in slack]])
        if len(self.slack) == 0:                                # the bound that ignores the risk part altogether
            self.slack = np.zeros((1, horizon))
        self.gain = self._gain()
        P, O = self.kernel.P[0], self.kernel.O[0]
        fail = P[:, :, -1]
        self.last = np.ascontiguousarray(np.stack([fail, fail * O[:, 0], fail * O[:, 1]], axis=1))
        width = self.histories.table.shape[2]
        self.root_plain, self.root_free = np.zeros((horizon + 1, 3)), np.zeros((horizon + 1, len(self.slack)))
        self.root_low = np.zeros((horizon + 1, width))
        self.values: dict[int, Bounds] = {}

    def _check_repair(self, a) -> bool:
        """True if the repair cost of level 1 covers the terms a p1 of the new component, for every repair step."""
        T = self.horizon
        for t in range(T):
            later = np.arange(t + 1, T)
            cover = (FAILURE_COST * a[later] * DISCOUNT ** (later - t) * self.path[later - t - 1]).sum()
            if cover > REPAIR_COST[1] - self.costs[1] or a.max() > 1.0 or a.min() < 0.0:
                return False
        return True

    def _gain(self) -> np.ndarray:
        """Sum of 1000 a p1 over the steps after an action on level 1 that leaves the followed set."""
        T, P = self.horizon, self.model.transition[1]
        O = np.stack([self.model.no_detection[1], self.model.detection[1]])
        out = np.zeros((T, 3, len(self.slack), self.histories.table.shape[2]))
        for t in range(T - 1):
            later = np.arange(t + 1, T)
            weight = FAILURE_COST * self.slack[:, later] * DISCOUNT ** (later - t)
            for j, (b, age, _) in enumerate(self.histories.beliefs[t]):
                if self.histories.links[t, 1, j] >= 0:
                    continue
                q = P[age].T @ b
                for outcome in range(2):
                    x = q * O[outcome]
                    out[t, outcome, :, j] = weight @ untouched_path(P, x / x.sum(), age + 1, T - t - 1)
                out[t, 2, :, j] = weight @ self.path[:T - t - 1]
        return out

    def solve(self, first: int = 0, report=None) -> Bounds:
        """Compute the values for a new level 0 at the steps down to ``first`` and return those of ``first``."""
        K, T, h = self.kernel, self.horizon, self.histories
        S, width, V = K.P.shape[-1], h.table.shape[2], len(self.slack)
        for t in range(min(self.values, default=T) - 1, first - 1, -1):
            if t == T - 1:
                q = float(self.model.initial[0] @ self.last[0, 0])
                value, act = _untouched(0.0, q, t, self.path, self.s2, self.costs, 0.0, 0.0, 0.0)
                self.root_plain[t] = value, act == 1, act == 2
                _free(0.0, q, t, self.s2, self.costs, self.slack, np.zeros((3, V)), self.root_free[t])
                _last_step(0.0, q, self.s2[t], self.s2[t + 1], self.costs, h.table[t, 0], h.table[t, 1], h.count[t],
                           self.root_low[t])
            else:
                depth = T - t + 1
                B, plain = np.zeros((depth, 3, S)), np.zeros((depth, 3, 3))
                free, low = np.zeros((depth, 3, V)), np.zeros((depth, 3, width))
                B[0, 0] = self.model.initial[0]
                _walk(t, 0, 0, T, B, K.P[0], K.lo[0], K.hi[0], K.O[0], self.last, self.path, self.s2, self.costs,
                      self.slack, h.table, h.links, h.count, self.gain, self.root_plain, self.root_free,
                      self.root_low, plain, free, low, np.zeros((depth, 3, V)), np.zeros((depth, 3, width)))
                self.root_plain[t], self.root_free[t], self.root_low[t] = plain[0, 0], free[0, 0], low[0, 0]
            value, inspections, repairs = self.root_plain[t]
            self.values[t] = Bounds(float(value), float(self.root_low[t, 0]), float(inspections), float(repairs))
            if report:
                report(t, self.values[t])
        return self.values[first]
