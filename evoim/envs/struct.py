"""Batched simulator of the k-out-of-n systems of IMP-MARL.

It reproduces ``imp_marl.environments.struct_env.Struct``: the same beliefs, the same costs and the same order
of the updates. Costs are positive here, while the benchmark returns negative rewards.

The cost of a step has four parts. Inspections cost 1 (0.2 with campaign cost) and repairs 20. With campaign
cost, a step with any inspection or repair costs 5 more. The risk part is 10,000 times the increase of the
system failure probability during the step, or 10,000 times the new value if the probability decreases. The new
value uses the beliefs before the inspection outcomes of the step.
"""
from __future__ import annotations

import functools
import os
from dataclasses import replace
from pathlib import Path

import numba as nb
import numpy as np

from evoim.envs._beliefs import (FAST, BeliefTree, CommonFactorModel, ComponentBeliefs, CorrelatedBeliefs,
                                 CorrelatedTree, DamageModel, k_out_of_n_failure, k_out_of_n_importance)
from evoim.envs.base import BatchEnv, Features, constant_field

HORIZON, DISCOUNT = 30, 0.95
FAILURE_COST, REPAIR_COST, CAMPAIGN_COST = 10_000.0, 20.0, 5.0


def third_party(*parts) -> Path:
    """Path inside ``third_party``; the environment variable EVOIM_THIRD_PARTY replaces the folder."""
    root = os.environ.get("EVOIM_THIRD_PARTY") or Path(__file__).resolve().parents[2] / "third_party"
    return Path(root).joinpath(*parts)


def model_file(name: str) -> Path:
    return third_party("imp_marl", "imp_marl", "environments", "pomdp_models", name)


def _damage_model(P, O, initial) -> DamageModel:
    """Model of one kind from the arrays of the benchmark (actions, ages, S, S) and (actions, S, 2)."""
    if not np.array_equal(P[0], P[1]) or np.ptp(P[2], axis=(0, 1)).max() > 0:
        raise ValueError("unexpected transition model: inspection must not change the damage, and a repair "
                         "must lead to one distribution")
    return DamageModel(initial=initial[None], repaired=P[2, 0, :1], transition=P[None, 0],
                       detection=O[None, 1, :, 1], no_detection=O[None, 1, :, 0])


@functools.lru_cache(maxsize=None)
def load_model(correlated: bool) -> tuple[DamageModel, CommonFactorModel | None]:
    """Deterioration model of the benchmark and, for correlated systems, the model of the common factor."""
    if not correlated:
        with np.load(model_file("Dr3031C10.npz")) as f:
            return _damage_model(f["P"][:, 0], f["O"][:, 0], f["belief0"][0, 0, :, 0]), None
    with np.load(model_file("Dr3031_H08.npz")) as f:
        if np.ptp(f["b0cR"], axis=0).max() > 0:
            raise ValueError("unexpected model: the damage after a repair must not depend on the common factor")
        # after a repair the benchmark sets the belief to ``b0cR``, not to the repair row of ``P``
        model = replace(_damage_model(f["P"], f["O"], f["belief0"]), repaired=f["b0cR"][:1].copy())
        return model, CommonFactorModel(prior=f["alpha0"].copy(), initial=f["belief0c"].copy())


@functools.lru_cache(maxsize=None)
def shared_trees(correlated: bool):
    """Trees used by all systems of one type in this process."""
    model, factor = load_model(correlated)
    if not correlated:
        return BeliefTree(model), None
    return BeliefTree(model, start_new=False), CorrelatedTree(model, factor)


@nb.njit(cache=True, fastmath=FAST)
def _struct_cost(action, before, after, inspect, campaign, discount, out):
    """Fill the rows inspection, repair, risk and campaign of ``out``; returns the number of inspections."""
    E, n = action.shape
    total = 0
    for e in range(E):
        ins = rep = 0
        for i in range(n):
            ins += action[e, i] == 1
            rep += action[e, i] == 2
        total += ins
        out[0, e] = discount * inspect * ins
        out[1, e] = discount * REPAIR_COST * rep
        rise = after[e] if after[e] < before[e] else after[e] - before[e]
        out[2, e] = discount * FAILURE_COST * rise
        out[3, e] = discount * campaign if ins + rep > 0 else 0.0
    return total


class StructEnv(BatchEnv):
    """``E`` episodes of one k-out-of-n system with ``n`` components.

    ``trees`` replaces the deterioration model: a pair ``(BeliefTree, CorrelatedTree or None)``.
    The argument ``priority`` of ``step`` has no effect because the benchmark has no budget. ``step`` accepts
    ``outcomes``, an array ``(E, n)`` of prescribed inspection outcomes, for the replay of recorded episodes.
    """

    def __init__(self, n: int, k: int, correlated: bool = False, campaign_cost: bool = False, name: str | None = None,
                 horizon: int = HORIZON, discount: float = DISCOUNT, trees=None):
        if not 1 <= k <= n or n < 2:
            raise ValueError("a system needs n >= 2 components and 1 <= k <= n")
        self.n, self.k, self.correlated, self.campaign_cost = n, k, bool(correlated), bool(campaign_cost)
        self.family = "struct_c" if correlated else "struct_uc"
        self.name = name or f"{self.family}_{n}" + ("_cc" if campaign_cost else "")
        self.horizon, self.discount = horizon, discount
        tree, factor_tree = trees or shared_trees(self.correlated)
        if horizon >= tree.ages:
            raise ValueError(f"the deterioration model covers {tree.ages - 1} steps")
        self.beliefs = CorrelatedBeliefs(tree, factor_tree, n) if correlated else ComponentBeliefs(tree, [0] * n)
        self.cost_inspect = 0.2 if campaign_cost else 1.0
        self._features = None

    def _reset(self):
        E = self.episodes
        self.beliefs.reset(E)
        self._failure = np.empty(E)
        self._after = np.empty(E)
        k_out_of_n_failure(self.beliefs.pf, self.k, self._failure)
        self._cost_inspect = constant_field(self.cost_inspect, E, self.n)
        self._cost_repair = constant_field(REPAIR_COST, E, self.n)
        self._close()
        self._lazy = {
            "pf": lambda: self.beliefs.feature("pf"),
            "pf_next": lambda: self.beliefs.feature("pf_next"),
            "p_detect": lambda: self.beliefs.feature("p_detect"),
            "cond_mean": lambda: self.beliefs.feature("cond_mean"),
            "last_outcome": lambda: self.beliefs.outcome.astype(np.int64),
            "steps_since_inspection": lambda: self._t - self.beliefs.seen,
            "steps_since_repair": lambda: self._t - self.beliefs.renewed,
            "importance": self._importance,
        }
        self._lazy_system = {"pf_sys": lambda: self._failure[:, None].copy()}
        if self.correlated:
            self._lazy_system["common_factor"] = self.beliefs.factor_mean

    def _close(self):
        for table in self._features or ():
            table.close()
        self._features = None

    def _importance(self):
        out = np.empty((self.episodes, self.n))
        k_out_of_n_importance(self.beliefs.pf, self.k, out)
        return out

    def features(self):
        if self._features is None:
            if self.episodes == 0 or self.done:
                raise RuntimeError("no current step: call reset first")
            assets = Features({"cost_inspect": self._cost_inspect, "cost_repair": self._cost_repair}, self._lazy)
            system = Features({"n": self.n, "k": self.k, "horizon": self.horizon,
                               "steps_left": self.horizon - self._t, "discount": self.discount,
                               "campaign_cost": self.campaign_cost}, self._lazy_system)
            self._features = assets, system
        return self._features

    def _step(self, action, priority=None, outcomes=None):
        self._close()
        b, t = self.beliefs, self._t
        last = t + 1 == self.horizon
        b.advance(action, t, last, self._key, self._stream_id, self.first, outcomes)
        k_out_of_n_failure(b.after, self.k, self._after)
        out = np.empty((4, self.episodes))
        inspections = _struct_cost(action, self._failure, self._after, self.cost_inspect,
                                   CAMPAIGN_COST if self.campaign_cost else 0.0, self.discount ** t, out)
        self._failure, self._after = self._after, self._failure
        if inspections and not last:                  # without outcomes the beliefs are those of ``after``
            k_out_of_n_failure(b.pf, self.k, self._failure)
        parts = {"inspection": out[0], "repair": out[1], "risk": out[2]}
        if self.campaign_cost:
            parts["campaign"] = out[3]
        return parts
