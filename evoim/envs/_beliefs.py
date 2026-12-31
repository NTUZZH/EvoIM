"""Damage beliefs of many components, stored once per inspection history.

The belief of a component without correlation is a function of its history since the start or the last repair:
a sequence of "not inspected", "no detection" and "detection". The histories form a tree. A node keeps the
quantities a step needs, so an episode only follows links; a belief is computed once, when a history occurs for
the first time. The tree is shared by all environments with the same deterioration model and survives between
runs.

With correlation the damage also depends on a common factor with 80 bins. A node then keeps the quantities per
bin, and every episode keeps its own posterior over the bins. A repair removes the dependence on the factor, so
a repaired component continues in an ordinary tree.

The number of nodes is bounded. When a tree is full, all nodes that no environment points to are removed; only
if the remaining nodes still fill more than half of the space is the tree enlarged.
"""
from __future__ import annotations

import weakref
from dataclasses import dataclass
from typing import NamedTuple

import numba as nb
import numpy as np

from evoim.envs.base import uniform_at

FAST = {"reassoc", "contract", "nsz"}                 # reorder sums; infinities and nan keep their meaning
MIN_DETECTION = 1e-5                                  # below this value the benchmark returns "no detection"

# columns of the record of a node
PF, PF_NEXT, P_DETECT, MEAN = 0, 1, 2, 3              # current belief of failure, next one, detection, mean damage
CHILD_NONE, CHILD_NO_DETECTION, CHILD_DETECTION = 4, 5, 6
PLACE = 7                                             # kind * 1024 + age


class Kernel(NamedTuple):
    """Deterioration and inspection model in the form the compiled functions read."""
    P: np.ndarray          # (kinds, ages, S, S), transition without repair, row = current state
    lo: np.ndarray         # (kinds, ages, S), first reachable state
    hi: np.ndarray         # (kinds, ages, S), last reachable state + 1
    O: np.ndarray          # (kinds, S, 2), probability of no detection and of detection
    w: np.ndarray          # (S,), damage state scaled to [0, 1]


@dataclass(frozen=True)
class DamageModel:
    """Deterioration model of one or more kinds of components."""
    initial: np.ndarray        # (kinds, S)
    repaired: np.ndarray       # (kinds, S), belief directly after a repair
    transition: np.ndarray     # (kinds, ages, S, S)
    detection: np.ndarray      # (kinds, S), detection probability per damage state
    no_detection: np.ndarray | None = None

    def kernel(self) -> Kernel:
        P = np.ascontiguousarray(self.transition, dtype=np.float64)
        reach = P > 0
        lo = np.argmax(reach, axis=-1).astype(np.int64)
        hi = (P.shape[-1] - np.argmax(reach[..., ::-1], axis=-1)).astype(np.int64)
        O1 = np.asarray(self.detection, dtype=np.float64)
        O0 = 1.0 - O1 if self.no_detection is None else np.asarray(self.no_detection, dtype=np.float64)
        S = P.shape[-1]
        return Kernel(P, lo, hi, np.ascontiguousarray(np.stack([O0, O1], axis=-1)), np.arange(S) / (S - 1.0))


def aligned(shape, line=64) -> np.ndarray:
    """Uninitialized float64 array that starts at a cache line."""
    size = int(np.prod(shape))
    raw = np.empty(size + line // 8)
    skip = (-raw.ctypes.data % line) // 8
    return raw[skip:skip + size].reshape(shape)


# ------------------------------------------------------------------------------------------ ordinary tree
class Tree(NamedTuple):
    rec: np.ndarray        # (capacity, 8), see the column names above; links are stored as floats, -1 = none
    q: np.ndarray          # (capacity, S), belief after the next transition, before any inspection
    size: np.ndarray       # (1,), nodes in use
    buf: np.ndarray        # (S,), work space


@nb.njit(cache=True, fastmath=FAST)
def _add_node(T, K, kind, age):
    """Store the belief in ``T.buf`` as a new node and return its number. The caller has checked the space."""
    new = T.size[0]
    T.size[0] = new + 1
    b, q, r = T.buf, T.q, T.rec
    S = b.size
    mean = 0.0
    for j in range(S):
        mean += b[j] * K.w[j]
        q[new, j] = 0.0
    for i in range(S):
        x = b[i]
        if x != 0.0:
            for j in range(K.lo[kind, age, i], K.hi[kind, age, i]):
                q[new, j] += x * K.P[kind, age, i, j]
    no_detection = 0.0
    for j in range(S):
        no_detection += q[new, j] * K.O[kind, j, 0]
    p = 1.0 - no_detection
    r[new, PF] = b[S - 1]
    r[new, PF_NEXT] = q[new, S - 1]
    r[new, P_DETECT] = p if p >= MIN_DETECTION else 0.0
    r[new, MEAN] = mean
    r[new, CHILD_NONE] = r[new, CHILD_NO_DETECTION] = r[new, CHILD_DETECTION] = -1.0
    r[new, PLACE] = kind * 1024 + age
    return new


@nb.njit(cache=True, fastmath=FAST)
def _grow(T, K, node, link):
    """Create the child of ``node`` for one event and return its number."""
    place = int(T.rec[node, PLACE])
    kind, age = place // 1024, place % 1024
    b = T.buf
    S = b.size
    if link == CHILD_NONE:
        for j in range(S):
            b[j] = T.q[node, j]
    else:
        o = link - CHILD_NO_DETECTION
        total = 0.0
        for j in range(S):
            b[j] = T.q[node, j] * K.O[kind, j, o]
            total += b[j]
        for j in range(S):
            b[j] /= total
    new = _add_node(T, K, kind, age + 1)
    T.rec[node, link] = new
    return new


@nb.njit(cache=True)
def _add_root(T, K, kind, belief):
    T.buf[:] = belief
    return _add_node(T, K, kind, 0)


@nb.njit(cache=True)
def _mark(live, ids):
    flat = ids.reshape(-1)
    for j in range(flat.size):
        if flat[j] >= 0:
            live[flat[j]] = True


@nb.njit(cache=True)
def _renumber(live, size, first_link, rec):
    """New number per node (-1 = removed); repairs the links and returns (map, kept)."""
    new = np.full(live.size, -1, dtype=np.int64)
    kept = 0
    for j in range(size):
        if live[j]:
            new[j] = kept
            kept += 1
    for j in range(size):
        if live[j]:
            for c in range(first_link, first_link + 3):
                child = int(rec[j, c])
                if child >= 0:
                    rec[j, c] = new[child]
    return new, kept


@nb.njit(cache=True)
def _move_rows(table, new, size):
    for j in range(size):
        k = new[j]
        if k >= 0 and k != j:
            for c in range(table.shape[1]):
                table[k, c] = table[j, c]


@nb.njit(cache=True)
def _apply(new, ids):
    flat = ids.reshape(-1)
    for j in range(flat.size):
        if flat[j] >= 0:
            flat[j] = new[flat[j]]


class _Store:
    """Memory management shared by both kinds of trees."""

    first_link: int
    roots: int

    def __init__(self, capacity: int):
        self.capacity = int(capacity)
        self.clients = weakref.WeakSet()
        self.collections = 0                          # number of times the tree was cleaned

    def attach(self, client) -> None:
        """``client.node_arrays(store)`` must return the integer arrays that hold node numbers."""
        self.clients.add(client)

    @property
    def nodes(self) -> int:
        return int(self.data.size[0])

    def make_room(self, need: int) -> None:
        """Provide space for at least ``need`` more nodes and update the node numbers of all clients."""
        size = self.nodes
        live = np.zeros(self.capacity, dtype=np.bool_)
        live[:self.roots] = True
        arrays = [a for client in list(self.clients) for a in client.node_arrays(self)]
        for a in arrays:
            _mark(live, a)
        new, kept = _renumber(live, size, self.first_link, self.data.rec)
        for table in self.tables():
            _move_rows(table, new, size)
        for a in arrays:
            _apply(new, a)
        self.data.size[0] = kept
        self.collections += 1
        if kept + need > self.capacity or 2 * kept > self.capacity:
            self.capacity = max(2 * self.capacity, kept + 2 * need)
            self.enlarge(kept)

    def tables(self) -> list:
        raise NotImplementedError

    def enlarge(self, kept: int) -> None:
        raise NotImplementedError


class BeliefTree(_Store):
    """Tree of histories of components without correlation."""

    first_link = CHILD_NONE

    def __init__(self, model: DamageModel, capacity: int = 200_000, start_new: bool = True):
        super().__init__(capacity)
        self.kernel = model.kernel()
        self.kinds, self.ages, self.states = self.kernel.P.shape[:3]
        self.data = self._allocate()
        self.start_root = np.full(self.kinds, -1, dtype=np.int64)
        if start_new:
            for kind in range(self.kinds):
                self.start_root[kind] = _add_root(self.data, self.kernel, kind, model.initial[kind])
        self.repair_root = self.start_root.copy()
        for kind in range(self.kinds):
            if not start_new or not np.array_equal(model.initial[kind], model.repaired[kind]):
                self.repair_root[kind] = _add_root(self.data, self.kernel, kind, model.repaired[kind])
        self.roots = self.nodes

    def _allocate(self) -> Tree:
        return Tree(aligned((self.capacity, 8)), aligned((self.capacity, self.states)),
                    np.zeros(1, dtype=np.int64), np.empty(self.states))

    def tables(self):
        return [self.data.rec, self.data.q]

    def enlarge(self, kept):
        old, self.data = self.data, self._allocate()
        self.data.rec[:kept], self.data.q[:kept] = old.rec[:kept], old.q[:kept]
        self.data.size[0] = kept


@nb.njit(cache=True)
def _start(T, root, node, pf, pf_next, p_detect, mean):
    E, n = node.shape
    for e in range(E):
        for i in range(n):
            c = root[i]
            node[e, i] = c
            pf[e, i], pf_next[e, i] = T.rec[c, PF], T.rec[c, PF_NEXT]
            p_detect[e, i], mean[e, i] = T.rec[c, P_DETECT], T.rec[c, MEAN]


@nb.njit(cache=True)
def _advance(T, K, repair_root, node, pf, pf_next, p_detect, mean, after, outcome, seen, renewed,
             action, given, key, stream, first, t, start, last):
    """Move the episodes from ``start`` on by one step; returns the first episode that did not fit.

    ``after`` receives the failure belief at the end of the step before the evidence of this step is used.
    ``given`` holds prescribed inspection outcomes (replay) or has no rows.
    """
    E, n = node.shape
    replay = given.shape[0] == E
    capacity = T.rec.shape[0]
    for e in range(start, E):
        if not last and capacity - T.size[0] < n:
            return e
        for i in range(n):
            a = action[e, i]
            if a == 2:
                c = repair_root[i]
                after[e, i] = T.rec[c, PF]
                outcome[e, i] = 2
                renewed[e, i] = t + 1
            else:
                after[e, i] = pf_next[e, i]
                if a == 0:
                    outcome[e, i] = 2
                    link = CHILD_NONE
                else:
                    if replay:
                        o = int(given[e, i])
                    else:
                        o = 1 if uniform_at(key, stream, first + e, t * n + i) < p_detect[e, i] else 0
                    outcome[e, i] = o
                    seen[e, i] = t + 1
                    link = CHILD_NO_DETECTION + o
                if last:
                    continue
                c = int(T.rec[node[e, i], link])
                if c < 0:
                    c = _grow(T, K, node[e, i], link)
            node[e, i] = c
            pf[e, i], pf_next[e, i] = T.rec[c, PF], T.rec[c, PF_NEXT]
            p_detect[e, i], mean[e, i] = T.rec[c, P_DETECT], T.rec[c, MEAN]
    return E


NO_GIVEN = np.zeros((0, 0), dtype=np.int8)


class ComponentBeliefs:
    """Beliefs of ``E x n`` components without correlation. ``kinds[i]`` selects the model of component i."""

    def __init__(self, tree: BeliefTree, kinds):
        self.tree = tree
        self.kinds = np.asarray(kinds, dtype=np.int64)
        self.n = self.kinds.size
        self.node = np.zeros((0, self.n), dtype=np.int64)
        tree.attach(self)

    def node_arrays(self, store):
        return [self.node]

    def _shape(self, E):
        if self.node.shape[0] != E:
            shape = (E, self.n)
            self.node = np.empty(shape, dtype=np.int64)
            self.pf, self.pf_next, self.p_detect, self.cond_mean, self.after = (np.empty(shape) for _ in range(5))
            self.outcome = np.empty(shape, dtype=np.int8)
            self.seen, self.renewed = np.empty(shape, dtype=np.int64), np.empty(shape, dtype=np.int64)
        self.outcome.fill(2)
        self.seen.fill(0)
        self.renewed.fill(0)

    def reset(self, E: int) -> None:
        self._shape(E)
        _start(self.tree.data, self.tree.start_root[self.kinds], self.node, self.pf, self.pf_next, self.p_detect,
               self.cond_mean)

    def advance(self, action, t, last, key, stream, first, given=None) -> None:
        tree, E, e = self.tree, action.shape[0], 0
        given = NO_GIVEN if given is None else given
        while True:
            e = _advance(tree.data, tree.kernel, tree.repair_root[self.kinds], self.node, self.pf, self.pf_next,
                         self.p_detect, self.cond_mean, self.after, self.outcome, self.seen, self.renewed,
                         action, given, key, stream, first, t, e, last)
            if e == E:
                return
            tree.make_room(self.n)

    def feature(self, name: str) -> np.ndarray:
        return getattr(self, name).copy()


# ------------------------------------------------------------------------------------------ correlated tree
class CommonFactorModel(NamedTuple):
    """Initial damage given the common factor."""
    prior: np.ndarray          # (B,), probability of each factor bin
    initial: np.ndarray        # (B, S), damage distribution per bin


D_AGE = 3                                             # column of the record; the links are columns 0 to 2
V_PF, V_NEXT, V_DETECT, V_MEAN = 0, 1, 2, 3           # rows of the stored vectors, order as in the ordinary tree


class FactorTree(NamedTuple):
    rec: np.ndarray            # (capacity, 4): links none, no detection, detection; age
    joint: np.ndarray          # (capacity, S (S + 1) / 2), see ``_factor_node``
    vec: np.ndarray            # (capacity, 4 * B), quantities per factor bin
    stamp: np.ndarray          # (capacity,), time stamp of ``memo``
    memo: np.ndarray           # (capacity, 2), values of the node for the episode at hand
    size: np.ndarray           # (1,)
    clock: np.ndarray          # (1,)
    buf: np.ndarray            # (S (S + 1) / 2,)
    start: np.ndarray          # (S, B), initial damage per bin, transposed
    prior: np.ndarray          # (B,)


@nb.njit(cache=True, fastmath=FAST)
def _factor_node(F, K, age):
    """Store the history in ``F.buf`` as a new node.

    ``buf`` holds, column by column, the upper triangle of the matrix J(d0, d): the probability of the history
    and of damage d now, given damage d0 at the start. Damage never decreases without repair, so d >= d0. The
    initial damage given a factor bin turns J into the quantities per bin; J itself does not depend on the bin.
    """
    new = F.size[0]
    F.size[0] = new + 1
    J, Q, V, A = F.buf, F.joint, F.vec, F.start
    S, B = A.shape
    # sums over the current damage: 0 all, 1 failure, 2 mean damage, 3 failure at the next step, 4 detection
    s = np.zeros((5, S))
    pos = 0
    for d in range(S):
        for d0 in range(d + 1):
            x = J[pos + d0]
            s[0, d0] += x
            s[2, d0] += x * K.w[d]
        if d == S - 1:
            for d0 in range(d + 1):
                s[1, d0] = J[pos + d0]
        pos += d + 1
    for c in range(Q.shape[1]):
        Q[new, c] = 0.0
    pos = 0
    for i in range(S):
        for j in range(K.lo[0, age, i], K.hi[0, age, i]):
            p = K.P[0, age, i, j]
            to = j * (j + 1) // 2
            for d0 in range(i + 1):
                Q[new, to + d0] += p * J[pos + d0]
        pos += i + 1
    pos = 0
    for d in range(S):
        o = K.O[0, d, 1]
        for d0 in range(d + 1):
            s[4, d0] += o * Q[new, pos + d0]
        if d == S - 1:
            for d0 in range(d + 1):
                s[3, d0] = Q[new, pos + d0]
        pos += d + 1
    total = np.zeros(B)
    for c in range(4 * B):
        V[new, c] = 0.0
    for d0 in range(S):
        s0, s1, s2, s3, s4 = s[0, d0], s[1, d0], s[2, d0], s[3, d0], s[4, d0]
        for b in range(B):
            total[b] += s0 * A[d0, b]
        for b in range(B):
            V[new, b] += s1 * A[d0, b]
        for b in range(B):
            V[new, B + b] += s3 * A[d0, b]
        for b in range(B):
            V[new, 2 * B + b] += s4 * A[d0, b]
        for b in range(B):
            V[new, 3 * B + b] += s2 * A[d0, b]
    for v in range(4):
        for b in range(B):
            V[new, v * B + b] /= total[b]
    F.rec[new, 0] = F.rec[new, 1] = F.rec[new, 2] = -1.0
    F.rec[new, D_AGE] = age
    F.stamp[new] = -1
    return new


@nb.njit(cache=True, fastmath=FAST)
def _factor_grow(F, K, node, link):
    J, Q = F.buf, F.joint
    S = F.start.shape[0]
    if link == 0:
        for c in range(J.size):
            J[c] = Q[node, c]
    else:
        pos = 0
        top = 0.0
        for d in range(S):
            o = K.O[0, d, link - 1]
            for d0 in range(d + 1):
                J[pos + d0] = o * Q[node, pos + d0]
                top = max(top, J[pos + d0])
            pos += d + 1
        for c in range(J.size):                       # the scale of J is free; keep it near one
            J[c] /= top
    new = _factor_node(F, K, int(F.rec[node, D_AGE]) + 1)
    F.rec[node, link] = new
    return new


@nb.njit(cache=True)
def _factor_root(F, K):
    F.buf[:] = 0.0
    S = F.start.shape[0]
    for d in range(S):
        F.buf[d * (d + 1) // 2 + d] = 1.0
    return _factor_node(F, K, 0)


class CorrelatedTree(_Store):
    """Tree of histories of components that have not been repaired yet and depend on the common factor."""

    first_link = 0
    roots = 1

    def __init__(self, model: DamageModel, factor: CommonFactorModel, capacity: int = 20_000):
        super().__init__(capacity)
        self.kernel = model.kernel()
        self.states = self.kernel.P.shape[2]
        self.factor = factor
        self.bins = factor.prior.size
        if np.triu(np.ones((self.states, self.states)))[self.kernel.P[0].max(axis=0) > 0].min() == 0:
            raise ValueError("the damage must not decrease without a repair")
        self.data = self._allocate()
        _factor_root(self.data, self.kernel)

    def _allocate(self) -> FactorTree:
        c, tri = self.capacity, self.states * (self.states + 1) // 2
        return FactorTree(aligned((c, 4)), aligned((c, tri)), aligned((c, 4 * self.bins)),
                          np.full(c, -1, dtype=np.int64), aligned((c, 2)), np.zeros(1, dtype=np.int64),
                          np.zeros(1, dtype=np.int64), np.empty(tri),
                          np.ascontiguousarray(self.factor.initial.T), np.ascontiguousarray(self.factor.prior))

    def tables(self):
        return [self.data.rec, self.data.joint, self.data.vec]

    def make_room(self, need):
        super().make_room(need)
        self.data.stamp[:] = -1

    def enlarge(self, kept):
        old, self.data = self.data, self._allocate()
        for a, b in ((self.data.rec, old.rec), (self.data.joint, old.joint), (self.data.vec, old.vec)):
            a[:kept] = b[:kept]
        self.data.size[0] = kept
        self.data.clock[0] = old.clock[0]


@nb.njit(cache=True, fastmath=FAST)
def _expect(alpha, e, lo, hi, V, node, offset):
    s = 0.0
    for b in range(lo, hi):
        s += alpha[e, b] * V[node, offset + b]
    return s


@nb.njit(cache=True, fastmath=FAST)
def _normalize(x):
    s = 0.0
    for b in range(x.size):
        s += x[b]
    for b in range(x.size):                           # zero avoids very slow denormal numbers; a floor above zero
        y = x[b] / s                                  # would let later evidence revive a bin that is ruled out
        x[b] = y if y >= 1e-250 else 0.0


@nb.njit(cache=True)
def _span(x, e, span):
    """Range of factor bins that carry the posterior up to a relative error of 1e-16."""
    top = 0.0
    for b in range(x.size):
        top = max(top, x[b])
    lo, hi = 0, x.size
    while x[lo] < 1e-18 * top:
        lo += 1
    while x[hi - 1] < 1e-18 * top:
        hi -= 1
    span[e, 0], span[e, 1] = lo, hi


@nb.njit(cache=True, fastmath=FAST)
def _advance_correlated(T, K, F, repair_root, node, fnode, alpha, span, pf, after, outcome, seen, renewed,
                        action, given, key, stream, first, t, start, last):
    """One step of the correlated system; returns the first episode that did not fit.

    The detection probability of every component uses the factor distribution of the beginning of the step. The
    outcomes update the factor one component after the other, and all beliefs are formed with the final result.
    """
    E, n = node.shape
    B = alpha.shape[1]
    V = F.vec
    replay = given.shape[0] == E
    new_alpha = np.empty(B)
    for e in range(start, E):
        if not last and (T.rec.shape[0] - T.size[0] < n or F.rec.shape[0] - F.size[0] < n):
            return e
        lo, hi = span[e, 0], span[e, 1]
        F.clock[0] += 1
        tick = F.clock[0]
        evidence = 0
        for i in range(n):
            a, f = action[e, i], fnode[e, i]
            if a == 2:
                c = repair_root[0]
                node[e, i], fnode[e, i] = c, -1
                pf[e, i] = after[e, i] = T.rec[c, PF]
                outcome[e, i] = 2
                renewed[e, i] = t + 1
                continue
            link = 0
            if f < 0:
                c = node[e, i]
                after[e, i] = T.rec[c, PF_NEXT]
                p = T.rec[c, P_DETECT]
            elif a == 1:
                if F.stamp[f] != tick:
                    F.stamp[f] = tick
                    F.memo[f, 0] = _expect(alpha, e, lo, hi, V, f, V_DETECT * B)
                    F.memo[f, 1] = _expect(alpha, e, lo, hi, V, f, V_NEXT * B)
                p = F.memo[f, 0]
                after[e, i] = F.memo[f, 1]
                if p < MIN_DETECTION:
                    p = 0.0
            else:
                p = 0.0
            if a == 0:
                outcome[e, i] = 2
            else:
                if replay:
                    o = int(given[e, i])
                else:
                    o = 1 if uniform_at(key, stream, first + e, t * n + i) < p else 0
                outcome[e, i] = o
                seen[e, i] = t + 1
                link = 1 + o
                if f >= 0:
                    if evidence == 0:
                        for b in range(B):
                            new_alpha[b] = alpha[e, b]
                    if o == 1:
                        for b in range(B):
                            new_alpha[b] *= V[f, V_DETECT * B + b]
                    else:
                        for b in range(B):
                            new_alpha[b] *= 1.0 - V[f, V_DETECT * B + b]
                    evidence += 1
                    if evidence % 16 == 0:
                        _normalize(new_alpha)
            if last:
                continue
            if f < 0:
                c = int(T.rec[node[e, i], CHILD_NONE + link])
                if c < 0:
                    c = _grow(T, K, node[e, i], CHILD_NONE + link)
                node[e, i] = c
                pf[e, i] = T.rec[c, PF]
            else:
                c = int(F.rec[f, link])
                if c < 0:
                    c = _factor_grow(F, K, f, link)
                fnode[e, i] = c
        if evidence > 0:
            _normalize(new_alpha)
            for b in range(B):
                alpha[e, b] = new_alpha[b]
            _span(new_alpha, e, span)
            lo, hi = span[e, 0], span[e, 1]
        F.clock[0] += 1
        tick = F.clock[0]
        row = V_NEXT if last else V_PF                # at the end of the horizon no new nodes are made
        for i in range(n):
            f = fnode[e, i]
            if f >= 0 and (action[e, i] == 0 or not last):
                if F.stamp[f] != tick:
                    F.stamp[f] = tick
                    F.memo[f, 0] = _expect(alpha, e, lo, hi, V, f, row * B)
                pf[e, i] = F.memo[f, 0]
                if action[e, i] == 0:
                    after[e, i] = F.memo[f, 0]
    return E


@nb.njit(cache=True, fastmath=FAST)
def _correlated_feature(T, F, node, fnode, alpha, span, row, out):
    E, n = node.shape
    B = alpha.shape[1]
    for e in range(E):
        F.clock[0] += 1
        tick = F.clock[0]
        for i in range(n):
            f = fnode[e, i]
            if f < 0:
                out[e, i] = T.rec[node[e, i], row]
            else:
                if F.stamp[f] != tick:
                    F.stamp[f] = tick
                    x = _expect(alpha, e, span[e, 0], span[e, 1], F.vec, f, row * B)
                    F.memo[f, 0] = 0.0 if row == V_DETECT and x < MIN_DETECTION else x
                out[e, i] = F.memo[f, 0]


class CorrelatedBeliefs:
    """Beliefs of ``E x n`` components whose initial damage shares a common factor."""

    ROWS = {"pf": V_PF, "pf_next": V_NEXT, "p_detect": V_DETECT, "cond_mean": V_MEAN}

    def __init__(self, tree: BeliefTree, factor_tree: CorrelatedTree, n: int):
        self.tree, self.factor_tree, self.n = tree, factor_tree, n
        self.node = np.zeros((0, n), dtype=np.int64)
        self.fnode = np.zeros((0, n), dtype=np.int64)
        tree.attach(self)
        factor_tree.attach(self)

    def node_arrays(self, store):
        return [self.node if store is self.tree else self.fnode]

    def reset(self, E: int) -> None:
        if self.node.shape[0] != E:
            shape = (E, self.n)
            self.node, self.fnode = np.empty(shape, dtype=np.int64), np.empty(shape, dtype=np.int64)
            self.alpha, self.span = np.empty((E, self.factor_tree.bins)), np.empty((E, 2), dtype=np.int64)
            self.pf, self.after = np.empty(shape), np.empty(shape)
            self.outcome = np.empty(shape, dtype=np.int8)
            self.seen, self.renewed = np.empty(shape, dtype=np.int64), np.empty(shape, dtype=np.int64)
        self.node.fill(-1)
        self.fnode.fill(0)
        self.alpha[:] = self.factor_tree.factor.prior
        self.span[:] = 0, self.factor_tree.bins
        self.outcome.fill(2)
        self.seen.fill(0)
        self.renewed.fill(0)
        _correlated_feature(self.tree.data, self.factor_tree.data, self.node, self.fnode, self.alpha, self.span,
                            V_PF, self.pf)

    def advance(self, action, t, last, key, stream, first, given=None) -> None:
        tree, factor_tree, E, e = self.tree, self.factor_tree, action.shape[0], 0
        given = NO_GIVEN if given is None else given
        while True:
            e = _advance_correlated(tree.data, tree.kernel, factor_tree.data, tree.repair_root, self.node, self.fnode,
                                    self.alpha, self.span, self.pf, self.after, self.outcome, self.seen, self.renewed,
                                    action, given, key, stream, first, t, e, last)
            if e == E:
                return
            for store in (tree, factor_tree):
                if store.capacity - store.nodes < self.n:
                    store.make_room(self.n)

    def feature(self, name: str) -> np.ndarray:
        if name == "pf":
            return self.pf.copy()
        out = np.empty((self.node.shape[0], self.n))
        _correlated_feature(self.tree.data, self.factor_tree.data, self.node, self.fnode, self.alpha, self.span,
                            self.ROWS[name], out)
        return out

    def factor_mean(self) -> np.ndarray:
        """Posterior mean of the common factor bin, scaled to [0, 1]; a larger value means more damage."""
        bins = self.factor_tree.bins
        return (self.alpha @ (np.arange(bins) / (bins - 1.0)))[:, None]


# ------------------------------------------------------------------------------------------ system failure
BLOCK = 128


@nb.njit(cache=True, fastmath=FAST)
def k_out_of_n_failure(pf, k, out):
    """Probability that fewer than ``k`` of the ``n`` components of each row work."""
    E, n = pf.shape
    r = n - k + 1                                     # number of failed components that fails the system
    q, p = np.empty((r, BLOCK)), np.empty(BLOCK)
    for e0 in range(0, E, BLOCK):
        w = min(BLOCK, E - e0)
        for j in range(r):
            for v in range(w):
                q[j, v] = 1.0 if j == 0 else 0.0
        for i in range(n):
            for v in range(w):
                p[v] = pf[e0 + v, i]
            for j in range(min(i + 1, r - 1), 0, -1):
                for v in range(w):
                    q[j, v] += p[v] * (q[j - 1, v] - q[j, v])
            for v in range(w):
                q[0, v] -= p[v] * q[0, v]
        for v in range(w):
            p[v] = 0.0
        for j in range(r):
            for v in range(w):
                p[v] += q[j, v]
        for v in range(w):
            out[e0 + v] = 1.0 - p[v]


@nb.njit(cache=True, fastmath=FAST)
def k_out_of_n_importance(pf, k, out):
    """Derivative of the system failure probability: exactly ``n - k`` of the other components have failed.

    Components of one system with the same belief get the identical value, so that a ranking by importance is
    not decided by rounding.
    """
    E, n = pf.shape
    distinct = np.empty(n, dtype=np.int64)
    r = n - k + 1
    W = 32
    before, q, p = np.empty((n, r, W)), np.empty((r, W)), np.empty(W)
    for e0 in range(0, E, W):
        w = min(W, E - e0)
        for sweep in range(2):                        # first the components before i, then those after i
            for j in range(r):
                for v in range(w):
                    q[j, v] = 1.0 if j == 0 else 0.0
            for m in range(n):
                i = m if sweep == 0 else n - 1 - m
                if sweep == 0:
                    for j in range(r):
                        for v in range(w):
                            before[i, j, v] = q[j, v]
                else:
                    for v in range(w):
                        p[v] = 0.0
                    for j in range(r):
                        for v in range(w):
                            p[v] += before[i, j, v] * q[r - 1 - j, v]
                    for v in range(w):
                        out[e0 + v, i] = p[v]
                for v in range(w):
                    p[v] = pf[e0 + v, i]
                for j in range(min(m + 1, r - 1), 0, -1):
                    for v in range(w):
                        q[j, v] += p[v] * (q[j - 1, v] - q[j, v])
                for v in range(w):
                    q[0, v] -= p[v] * q[0, v]
        for e in range(e0, e0 + w):
            found = 0
            for i in range(n):
                j = found - 1
                while j >= 0 and pf[e, distinct[j]] != pf[e, i]:
                    j -= 1
                if j >= 0:
                    out[e, i] = out[e, distinct[j]]
                else:
                    distinct[found] = i
                    found += 1
