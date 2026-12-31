"""Functions and action codes that a policy program can use besides numpy.

All arrays have shape ``(episodes, components)``. The helpers aggregate over the components of one
system and never over episodes, so the decision for one system cannot depend on another one.
"""

from __future__ import annotations

import numpy as np
from numba import njit, types

from evoim.envs.base import INSPECT, MAJOR_REPAIR, NO_ACTION, REPAIR, REPLACE

ACTION_CODES = {
    "NO_ACTION": NO_ACTION,
    "INSPECT": INSPECT,
    "REPAIR": REPAIR,
    "MAJOR_REPAIR": MAJOR_REPAIR,
    "REPLACE": REPLACE,
}


class HelperError(ValueError):
    """Wrong use of a helper. The message is written for the author of the rule."""


# One signature for all callers. Without it, numba would compile a second version at the first call with the
# read-only arrays of an environment, inside a rule and under its limits.
_SIGNATURE = types.Tuple((types.Array(types.boolean, 2, "C"), types.boolean))(
    types.Array(types.float64, 2, "C", readonly=True), types.Array(types.int64, 1, "C", readonly=True),
    types.Array(types.boolean, 2, "C", readonly=True))


@njit(_SIGNATURE, cache=True)
def _top_kernel(score, count, mask):
    """Mark the ``count[e]`` highest scores inside ``mask`` for every row. Ties: lower index first.

    ``count`` holds one value for all rows or one per row. The second result is False when a score is nan.
    """
    rows, n = score.shape
    chosen = np.zeros((rows, n), dtype=np.bool_)
    for e in range(rows):
        inside = 0
        for i in range(n):
            if np.isnan(score[e, i]):
                return chosen, False
            if mask[e, i]:
                inside += 1
        m = count[e] if count.size > 1 else count[0]
        if m <= 0 or inside == 0:
            continue
        if m >= inside:
            for i in range(n):
                chosen[e, i] = mask[e, i]
            continue
        if m <= 8:
            for _ in range(m):
                best = -1
                for i in range(n):
                    if mask[e, i] and not chosen[e, i] and (best < 0 or score[e, i] > score[e, best]):
                        best = i
                chosen[e, best] = True
        else:
            order = np.argsort(-score[e], kind="mergesort")
            left = m
            for j in range(n):
                i = order[j]
                if mask[e, i]:
                    chosen[e, i] = True
                    left -= 1
                    if left == 0:
                        break
    return chosen, True


def top(score, m, mask=None):
    """Boolean array ``(E, n)``: the ``m`` highest scores of each system inside ``mask``.

    ``m`` is a number or an array ``(E, 1)``; it is rounded to the nearest integer. Equal scores are
    ordered by component index.
    """
    score = np.asarray(score, dtype=np.float64)
    if mask is not None:
        mask = np.asarray(mask)
        if mask.dtype != np.bool_:
            raise HelperError("top: mask must be a boolean array, for example assets['pf'] > c['x']")
        if mask.shape != score.shape:
            try:
                score, mask = np.broadcast_arrays(score, mask)
            except ValueError:
                raise HelperError(
                    f"top: score has shape {score.shape} and mask has shape {mask.shape}") from None
    if score.ndim != 2:
        raise HelperError(f"top: score must have shape (episodes, components), got {score.shape}")
    if mask is None:
        mask = np.ones(score.shape, dtype=np.bool_)
    if isinstance(m, (int, float)) and m == m:
        count = np.array([round(min(max(m, 0), score.shape[1]))], dtype=np.int64)
    else:
        count = np.asarray(m, dtype=np.float64)
        if count.ndim == 2 and count.shape[1] == 1:
            count = count[:, 0]
        if count.ndim > 1 or (count.ndim == 1 and count.shape[0] not in (1, score.shape[0])):
            raise HelperError(f"top: m must be a number or an array (episodes, 1), got shape {np.shape(m)}")
        if np.isnan(count).any():
            raise HelperError("top: m is not a number (nan)")
        count = np.clip(np.rint(np.atleast_1d(count)), 0, score.shape[1]).astype(np.int64)
    chosen, valid = _top_kernel(np.ascontiguousarray(score), count, np.ascontiguousarray(mask))
    if not valid:
        raise HelperError("top: score contains values that are not a number (nan)")
    return chosen


def _per_system(name, x):
    x = np.asarray(x)
    if x.ndim != 2:
        raise HelperError(f"{name}: expected an array (episodes, components), got shape {x.shape}")
    return x


def system_sum(x):
    """Sum over the components of each system, shape ``(E, 1)``."""
    return _per_system("system_sum", x).sum(axis=1, keepdims=True)


def system_max(x):
    """Largest value over the components of each system, shape ``(E, 1)``."""
    return _per_system("system_max", x).max(axis=1, keepdims=True)


def system_mean(x):
    """Mean over the components of each system, shape ``(E, 1)``."""
    return _per_system("system_mean", x).mean(axis=1, keepdims=True)


HELPERS = {"top": top, "system_sum": system_sum, "system_max": system_max, "system_mean": system_mean}


def warm_up():
    """Call the numba kernel once, so that no rule is charged for the first call."""
    top(np.zeros((2, 12)), 1)
    top(np.zeros((2, 12)), 9)
