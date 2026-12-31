"""Near-optimal policy of one turbine by dynamic programming on a grid of beliefs.

``exact_farm`` gives the optimal cost for the official accounting without campaign cost. With campaign cost, and with
the accounting per level, the two controllable levels cannot be separated and the complete tree of histories is too
large. Here at most ``nodes`` beliefs per level and age are kept as a grid. They are spread evenly over the reachable
beliefs, which are described by their failure probabilities of the next years without action, and any other belief is
written as a mixture of close grid points. Backward recursion over all pairs of grid points gives an estimate of the
optimal cost (``value``), which is neither an upper nor a lower bound. The policy looks one step ahead: it follows the
true beliefs, computes the exact cost of the step and the exact probabilities of the outcomes, and interpolates the
value of the following beliefs. Its cost in the simulator is an upper bound of the optimal cost up to the sampling
error.
"""
from __future__ import annotations

import numba as nb
import numpy as np

from evoim.baselines.exact_farm import TurbineCosts
from evoim.baselines.released_networks import FullBeliefs
from evoim.envs._beliefs import FAST, MIN_DETECTION
from evoim.envs.base import REPAIR, BatchEnv
from evoim.envs.owf import FAILURE_COST, HORIZON, REPAIR_COST, fixed_level, load_model
from evoim.envs.struct import DISCOUNT

AHEAD = 8                   # years of the comparison
SOFT = 30.0                 # expected failure cost above which differences count less
SIDE = 3                    # grid points per interpolation on each side of the failure probability
NEAR = 2 * SIDE


@nb.njit(cache=True, fastmath=FAST, error_model="numpy")
def _push(P, lo, hi, b, q):
    q[:] = 0.0
    for i in range(b.size):
        if b[i] != 0.0:
            for j in range(lo[i], hi[i]):
                q[j] += b[i] * P[i, j]


@nb.njit(cache=True, fastmath=FAST, error_model="numpy")
def _coordinates(P, lo, hi, age, b, out, w1, w2):
    """Failure probabilities of the next years without action, times 1,000 (second half), and the same with less
    weight on high values (first half). The first half measures distances, the second half gives the mixtures."""
    w1[:] = b
    for j in range(AHEAD):
        z = FAILURE_COST * w1[-1]
        out[j], out[AHEAD + j] = z / (1.0 + z / SOFT), z
        if age + j < P.shape[0]:
            _push(P[age + j], lo[age + j], hi[age + j], w1, w2)
            w1[:] = w2


@nb.njit(cache=True, fastmath=FAST, error_model="numpy")
def _spread(F, most):
    """Indices of at most ``most`` rows, each the farthest from the ones chosen before."""
    n = F.shape[0]
    far = np.full(n, 1e99)
    heads, k, new = np.empty(most, np.int64), 0, 0
    while k < most:
        heads[k] = new
        k += 1
        new, best = -1, 1e-9
        for i in range(n):
            d = 0.0
            for c in range(AHEAD):
                d += abs(F[i, c] - F[heads[k - 1], c])
            far[i] = min(far[i], d)
            if far[i] > best:
                best, new = far[i], i
        if new < 0:
            break
    return heads[:k], far


@nb.njit(cache=True)
def _closest_mixture(G, w, start):
    """Weights with sum 1 that minimize ``w G w``, by the algorithm of Wolfe for the point of least norm in a hull.

    ``w`` holds the weight 1 at ``start`` when called.
    """
    n = w.size
    inside = np.zeros(n, np.bool_)
    inside[start] = True
    v, L, order = np.zeros(n), np.zeros((n, n)), np.zeros(n, np.int64)
    for _ in range(4 * n):
        slope = G @ w
        level, best = 0.0, -1
        for i in range(n):
            level += w[i] * slope[i]
            if not inside[i] and (best < 0 or slope[i] < slope[best]):
                best = i
        if best < 0 or slope[best] >= level * (1.0 - 1e-9):
            return
        inside[best] = True
        while True:
            m = 0
            for i in range(n):
                if inside[i]:
                    order[m] = i
                    m += 1
            for i in range(m):                                    # solve G v = 1 on the chosen points (Cholesky)
                for j in range(i + 1):
                    x = G[order[i], order[j]]
                    for k in range(j):
                        x -= L[i, k] * L[j, k]
                    L[i, j] = np.sqrt(max(x, 1e-300)) if i == j else x / L[j, j]
            for i in range(m):
                x = 1.0
                for k in range(i):
                    x -= L[i, k] * v[k]
                v[i] = x / L[i, i]
            for i in range(m - 1, -1, -1):
                x = v[i]
                for k in range(i + 1, m):
                    x -= L[k, i] * v[k]
                v[i] = x / L[i, i]
            total = v[:m].sum()
            step = 1.0
            for i in range(m):
                v[i] /= total
                if v[i] <= 0.0:
                    step = min(step, w[order[i]] / (w[order[i]] - v[i]))
            for i in range(m):
                w[order[i]] += step * (v[i] - w[order[i]])
                if v[i] <= 0.0 and w[order[i]] <= 1e-12:
                    w[order[i]] = 0.0
                    inside[order[i]] = False
            if step == 1.0:
                break


@nb.njit(cache=True, fastmath=FAST, error_model="numpy")
def _mix(F, first, last, f, at, w, G):
    """Write a point as a mixture of close grid points: indices ``at`` and weights ``w`` with sum 1.

    The candidates are the ``SIDE`` closest points with a lower failure probability and as many with a higher one. The
    weights minimize the squared distance of the mixture.
    """
    d = np.full(NEAR, 1e99)
    at[:] = -1
    for r in range(first, last):
        x = 0.0
        for c in range(AHEAD):
            x += (f[c] - F[r, c]) ** 2
        low = 0 if F[r, 0] < f[0] else SIDE
        j = low + SIDE - 1
        if x < d[j]:
            while j > low and d[j - 1] > x:
                d[j], at[j] = d[j - 1], at[j - 1]
                j -= 1
            d[j], at[j] = x, r
    start = 0 if d[0] < d[SIDE] else SIDE
    for i in range(NEAR):
        if at[i] < 0:
            at[i], d[i] = at[start], d[start]
    w[:] = 0.0
    w[start] = 1.0
    if d[start] < 1e-18:
        return
    n = NEAR
    for i in range(n):
        for j in range(n):
            x = 0.0
            for c in range(AHEAD, 2 * AHEAD):
                x += (F[at[i], c] - f[c]) * (F[at[j], c] - f[c]) * (10.0 if c == AHEAD else 1.0)
            G[i, j] = x
        G[i, i] += 0.01 * d[i]                               # prefers close points
    _closest_mixture(G, w, start)


@nb.njit(cache=True, fastmath=FAST, error_model="numpy")
def _mix_all(F, points, at, w):
    G = np.empty((NEAR, NEAR))
    for i in range(points.shape[0]):
        _mix(F, 0, F.shape[0], points[i], at[i], w[i], G)


@nb.njit(cache=True, fastmath=FAST, error_model="numpy", inline="always")
def _risk(pa, pb, na, nb_, s2, s2n, a0, a1, official, r0, r1):
    before = 1.0 - (1.0 - pa) * (1.0 - pb) * s2
    x0 = r0 if a0 == 2 else na
    x1 = r1 if a1 == 2 else nb_
    if official and a1 == 1:
        new = 1.0 - (1.0 - x1) ** 3
    elif official and a0 == 1:
        new = 1.0 - (1.0 - x0) ** 3
    else:
        new = 1.0 - (1.0 - x0) * (1.0 - x1) * s2n
    return FAILURE_COST * (new if new < before else new - before)


@nb.njit(cache=True, fastmath=FAST, error_model="numpy", inline="always")
def _step_cost(a0, a1, costs):
    c = (costs[0] if a0 == 1 else (REPAIR_COST[0] if a0 == 2 else 0.0))
    c += (costs[1] if a1 == 1 else (REPAIR_COST[1] if a1 == 2 else 0.0))
    return c + (costs[2] if a0 == 1 or a1 > 0 else 0.0)


@nb.njit(cache=True, fastmath=FAST, error_model="numpy")
def _backup(V, M0, M1, x0, k0, u0, x1, k1, u1, s2, s2n, official, costs, r0, r1, last, out):
    """Values of all pairs of grid points.

    ``x`` holds p, q and the detection probability per point; ``k`` and ``u`` are the grid points and weights of its
    children without inspection, without detection and with detection.
    """
    width = 1 if last else V.shape[1]
    Q = np.zeros((3, width), np.float32)
    E = np.zeros((3, 3, M1), np.float32)
    for i in range(M0):
        if not last:
            Q[:] = 0.0
            for n in range(NEAR):
                a, b, c = k0[0, i, n], k0[1, i, n], k0[2, i, n]
                ua, ub, uc = u0[0, i, n], u0[1, i, n] * (1.0 - x0[2, i]), u0[2, i, n] * x0[2, i]
                for j in range(width):
                    Q[0, j] += ua * V[a, j]
                    Q[1, j] += ub * V[b, j] + uc * V[c, j]
            for j in range(width):
                Q[2, j] = V[0, j]
            for a0 in range(3):
                for j in range(M1):
                    e0 = e1 = e2 = 0.0
                    for n in range(NEAR):
                        e0 += u1[0, j, n] * Q[a0, k1[0, j, n]]
                        e1 += u1[1, j, n] * Q[a0, k1[1, j, n]]
                        e2 += u1[2, j, n] * Q[a0, k1[2, j, n]]
                    E[a0, 0, j] = DISCOUNT * e0
                    E[a0, 1, j] = DISCOUNT * ((1.0 - x1[2, j]) * e1 + x1[2, j] * e2)
                    E[a0, 2, j] = DISCOUNT * Q[a0, 0]
        for j in range(M1):
            best = 1e30
            for a0 in range(3):
                for a1 in range(3):
                    c = _risk(x0[0, i], x1[0, j], x0[1, i], x1[1, j], s2, s2n, a0, a1, official, r0, r1)
                    c += _step_cost(a0, a1, costs)
                    if not last:
                        c += E[a0, a1, j]
                    best = min(best, c)
            out[i, j] = best


@nb.njit(cache=True, fastmath=FAST, error_model="numpy")
def _look_ahead(B, ages, V, F, offsets, P, lo, hi, O, s2, s2n, official, costs, r0, r1, last, action):
    """Best action of every turbine ``B[e, level]`` for one step."""
    S = B.shape[2]
    child, chance, G = np.empty((2, 3, S)), np.empty((2, 3)), np.empty((NEAR, NEAR))
    at, u = np.zeros((2, 3, NEAR), np.int64), np.zeros((2, 3, NEAR))
    w1, w2, f = np.empty(S), np.empty(S), np.empty(2 * AHEAD)
    for e in range(B.shape[0]):
        for k in range(2):
            age = ages[e, k]
            _push(P[k, age], lo[k, age], hi[k, age], B[e, k], child[k, 0])
            clear = seen = 0.0
            for j in range(S):
                clear += child[k, 0, j] * O[k, j, 0]
                seen += child[k, 0, j] * O[k, j, 1]
            detect = 1.0 - clear if 1.0 - clear >= MIN_DETECTION else 0.0
            chance[k, 0], chance[k, 1], chance[k, 2] = 1.0, 1.0 - detect, detect
            for j in range(S):
                child[k, 1, j] = child[k, 0, j] * O[k, j, 0] / clear
                child[k, 2, j] = child[k, 0, j] * O[k, j, 1] / seen if detect > 0.0 else child[k, 0, j]
            if not last:
                for c in range(3):
                    _coordinates(P[k], lo[k], hi[k], age + 1, child[k, c], f, w1, w2)
                    _mix(F[k], offsets[k, age + 1], offsets[k, age + 2], f, at[k, c], u[k, c], G)
        best = 1e30
        for a0 in range(3):
            for a1 in range(3):
                c = _risk(B[e, 0, S - 1], B[e, 1, S - 1], child[0, 0, S - 1], child[1, 0, S - 1], s2, s2n, a0, a1,
                          official, r0, r1) + _step_cost(a0, a1, costs)
                if not last:
                    for o0 in range(2 if a0 == 1 else 1):
                        w0 = chance[0, 1 + o0] if a0 == 1 else 1.0
                        for o1 in range(2 if a1 == 1 else 1):
                            w = DISCOUNT * w0 * (chance[1, 1 + o1] if a1 == 1 else 1.0)
                            for i in range(1 if a0 == 2 else NEAR):
                                x = 1.0 if a0 == 2 else u[0, a0 + o0, i]
                                m = 0 if a0 == 2 else at[0, a0 + o0, i]
                                if x > 0.0:
                                    if a1 == 2:
                                        c += w * x * V[m, 0]
                                    else:
                                        for j in range(NEAR):
                                            c += w * x * u[1, a1 + o1, j] * V[m, at[1, a1 + o1, j]]
                if c < best:
                    best, action[e, 0], action[e, 1] = c, a0, a1


class BeliefGrid:
    """Grid of the beliefs of one level, age by age, with the children of every grid point as mixtures.

    The grid of an age is spread over all beliefs that follow from the grid of the age before.
    """

    def __init__(self, model, level: int, nodes: int, horizon: int):
        kernel = model.kernel()
        P, lo, hi, O = kernel.P[level], kernel.lo[level], kernel.hi[level], kernel.O[level]
        S = P.shape[-1]
        w1, w2 = np.empty(S), np.empty(S)
        reps, points, numbers, children, weights = [model.initial[level][None]], [], [], [], []
        f = np.empty((1, 2 * AHEAD))
        _coordinates(P, lo, hi, 0, reps[0][0], f[0], w1, w2)
        points.append(f)
        self.widths, first = [], 0
        for age in range(horizon):
            b = reps[-1]
            q = b @ P[age]
            clear = q @ O[:, 0]
            detect = np.where(1.0 - clear >= MIN_DETECTION, 1.0 - clear, 0.0)
            seen = np.maximum((q @ O[:, 1])[:, None], 1e-300)
            c = np.concatenate([q, q * O[:, 0] / clear[:, None], q * O[:, 1] / seen])
            f = np.empty((len(c), 2 * AHEAD))
            for i in range(len(c)):
                _coordinates(P, lo, hi, age + 1, c[i], f[i], w1, w2)
            heads, far = _spread(f, nodes)
            self.widths.append(float(far.max()))
            at, w = np.zeros((len(c), NEAR), np.int64), np.zeros((len(c), NEAR))
            _mix_all(f[heads], f, at, w)
            first += len(b)
            numbers.append(np.stack([b[:, -1], q[:, -1], detect]))
            children.append(at.reshape(3, -1, NEAR) + first)
            weights.append(w.reshape(3, -1, NEAR))
            reps.append(c[heads])
            points.append(f[heads])
        self.offsets = np.concatenate([[0], np.cumsum([len(r) for r in reps])])
        self.numbers = np.ascontiguousarray(np.concatenate(numbers, axis=1))
        self.points = np.concatenate(points)
        self.children = np.ascontiguousarray(np.concatenate(children, axis=1))
        self.weights = np.ascontiguousarray(np.concatenate(weights, axis=1))


class GridTurbine:
    """Dynamic program for one turbine and the policy that follows from it."""

    def __init__(self, costs: TurbineCosts, official: bool = True, nodes: tuple = (200, 200), horizon: int = HORIZON,
                 levels: tuple | None = None, model=None):
        self.model = model or load_model()
        self.costs = np.array([costs.inspect0, costs.inspect1, costs.campaign])
        self.official, self.horizon = official, horizon
        self.levels = levels or tuple(BeliefGrid(self.model, k, nodes[k], horizon) for k in (0, 1))
        self.s2 = 1.0 - fixed_level(self.model)
        self.new = [self.model.repaired[k][-1] for k in (0, 1)]
        self.tables = self._solve()
        self.value = float(self.tables[0][0, 0])
        kernel = self.model.kernel()
        most = max(len(x.points) for x in self.levels)
        self._points = np.zeros((2, most, 2 * AHEAD))
        for k, x in enumerate(self.levels):
            self._points[k, :len(x.points)] = x.points
        self._offsets = np.stack([x.offsets for x in self.levels])
        self._kernel = [np.ascontiguousarray(a[:2]) for a in (kernel.P, kernel.lo, kernel.hi, kernel.O)]

    def _solve(self):
        a, b = self.levels
        tables = [None] * self.horizon + [np.zeros((1, 1), np.float32)]
        for t in range(self.horizon - 1, -1, -1):
            out = np.empty((a.offsets[t + 1], b.offsets[t + 1]), np.float32)
            _backup(tables[t + 1], *out.shape, a.numbers, a.children, a.weights, b.numbers, b.children, b.weights,
                    self.s2[t], self.s2[t + 1], self.official, self.costs, *self.new, t == self.horizon - 1, out)
            tables[t] = out
        return tables

    def actions(self, beliefs: np.ndarray, ages: np.ndarray, t: int) -> np.ndarray:
        """Actions ``(M, 2)`` for ``M`` turbines with beliefs ``(M, 2, S)`` and years since the last repair."""
        out = np.zeros(ages.shape, np.int8)
        _look_ahead(beliefs, ages, self.tables[t + 1], self._points, self._offsets, *self._kernel, self.s2[t],
                    self.s2[t + 1], self.official, self.costs, *self.new, t == self.horizon - 1, out)
        return out


def simulate_lookahead(problem: GridTurbine, env: BatchEnv, episodes: int, stream: str, first: int = 0,
                       block: int = 5_000):
    """Costs ``(E,)`` and mean numbers of inspections and repairs per level; every turbine acts on its own."""
    costs, counts = [], np.zeros((2, 2))
    for start in range(first, first + episodes, block):
        size = min(block, first + episodes - start)
        env.reset(size, stream, start)
        beliefs = FullBeliefs(env, problem.model)
        b, ages, cost = beliefs.start(), np.zeros((size, env.n), np.int64), np.zeros(size)
        while not env.done:
            t = env.t
            pairs = np.ascontiguousarray(b).reshape(-1, 2, b.shape[2])
            action = problem.actions(pairs, ages.reshape(-1, 2), t).reshape(size, env.n)
            beliefs.before_step()
            cost += sum(env.step(action).values())
            b = beliefs.after_step(action)
            ages = np.where(action == REPAIR, 0, ages + 1)
            for k in (1, 2):
                counts[k - 1] += (action == k).reshape(-1, 2).sum(axis=0)
        costs.append(cost)
    return np.concatenate(costs), counts / episodes
