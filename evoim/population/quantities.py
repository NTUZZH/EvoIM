"""Decision quantities with units, computed from the beliefs, the deterioration model and the prices.

Notation: the failure probability of a unit (a k-out-of-n system or a turbine) is linear in the belief ``p_i`` of each
component. All other components evolve without action for ``h`` steps. ``p(h)`` is the belief ``h`` steps ahead,
``r(h)`` the belief ``h`` steps after a renewal, ``I(h)`` the derivative of the unit failure probability with
respect to ``p_i`` at the beliefs ``h`` steps ahead, and ``F`` the failure price. A repair takes one step.

* ``risk_wait(h)   = F [I(h) p(h) - I(0) p(0)]``
* ``repair_gain(h) = F [I(h) (p(h) - r(h-1)) - I(0) (p(0) - r(0))]``
* ``inspection_value(h) = sum_o P(o) max(0, g_o - C) - max(0, sum_o P(o) g_o - C)`` with the repair price ``C`` and
  ``g_o = F [I(h) (p(h|o) - r(h-2)) - I(1) (p(1|o) - r(0))]``, the gain of a repair in the next step after outcome ``o``
* ``shared_risk``: the simulators charge the complete new failure probability in a step in which it falls. Such a
  repair costs ``F P(0 | component renewed)`` once per unit. If the failure probability of the unit does not fall in
  spite of the repair, the simulators charge its increase only, and the quantity is ``-F I(0) (p(0) - r(0))``. For one
  repair and discount 1 the risk cost avoided in the simulator is ``repair_gain(h) - shared_risk``.

The belief after the next transition is stored in every node of the tree. A quantity ``h`` steps ahead is therefore
one inner product per node with a vector that depends on the age and on ``h`` only.
"""
from __future__ import annotations

import numba as nb
import numpy as np

from evoim.envs._beliefs import FAST, P_DETECT, PF, PLACE

COLUMNS = 3                                            # p(h); P(detection) p(h | detection); same for one step


class Lookahead:
    """Tables of one deterioration model. ``ahead[kind, a, h]`` holds P(failed at age a + h | damage at age a)."""

    def __init__(self, tree, model):
        P = tree.kernel.P
        kinds, ages, S = P.shape[:3]
        self.tree = tree
        self.ahead = np.zeros((kinds, ages + 1, ages + 1, S))
        self.ahead[:, :, 0, S - 1] = 1.0
        for kind in range(kinds):
            for a in range(ages - 1, -1, -1):
                for h in range(1, ages - a + 1):
                    self.ahead[kind, a, h] = P[kind, a] @ self.ahead[kind, a + 1, h - 1]
        self.renewed = np.einsum("ks,khs->kh", model.repaired, self.ahead[:, 0])      # (kinds, h)
        self._memo = np.empty((0, COLUMNS))
        self._stamp = np.empty(0, dtype=np.int64)
        self._tick = 0

    def beliefs(self, node, h: int):
        """Arrays ``(E, n)``: p(h), P(det) p(h | det) and P(det) p(1 | det)."""
        data = self.tree.data
        if self._stamp.size < data.rec.shape[0]:
            self._memo = np.empty((data.rec.shape[0], COLUMNS))
            self._stamp = np.zeros(data.rec.shape[0], dtype=np.int64)
        self._tick += 1
        out = np.empty((COLUMNS,) + node.shape)
        _look(data.rec, data.q, self.tree.kernel.O, self.ahead, node, h, self._memo, self._stamp, self._tick, out)
        return out


@nb.njit(cache=True, fastmath=FAST)
def _look(rec, q, O, ahead, node, h, memo, stamp, tick, out):
    E, n = node.shape
    S = q.shape[1]
    for e in range(E):
        for i in range(n):
            c = node[e, i]
            if stamp[c] != tick:
                stamp[c] = tick
                place = int(rec[c, PLACE])
                kind, age = place // 1024, place % 1024
                v = ahead[kind, age + 1, h - 1]
                x = y = 0.0
                for j in range(S):
                    m = q[c, j] * v[j]
                    x += m
                    y += m * O[kind, j, 1]
                memo[c, 0], memo[c, 1], memo[c, 2] = x, y, q[c, S - 1] * O[kind, S - 1, 1]
            for k in range(3):
                out[k, e, i] = memo[c, k]


@nb.njit(cache=True)
def repair_gain(F, pf, now, pf_h, then, new0, new_h, out):
    """``new0`` and ``new_h`` hold r(0) and r(h-1) per component."""
    for e in range(pf.shape[0]):
        for i in range(pf.shape[1]):
            out[e, i] = F * (then[e, i] * (pf_h[e, i] - new_h[i]) - now[e, i] * (pf[e, i] - new0[i]))


@nb.njit(cache=True)
def inspection_value(F, C, look, pf_next, p_detect, next_, then, new0, new_h, out):
    """``look`` is the result of ``Lookahead.beliefs``; ``new_h`` holds r(h-2) per component."""
    for e in range(pf_next.shape[0]):
        for i in range(pf_next.shape[1]):
            p = p_detect[e, i]
            if p <= 0.0:
                out[e, i] = 0.0
                continue
            a, b = F * then[e, i], F * next_[e, i]
            both = a * (look[0, e, i] - new_h[i]) - b * (pf_next[e, i] - new0[i]) - C[i]
            seen = a * (look[1, e, i] - p * new_h[i]) - b * (look[2, e, i] - p * new0[i]) - p * C[i]
            out[e, i] = max(0.0, max(0.0, seen) + max(0.0, both - seen) - max(0.0, both))
