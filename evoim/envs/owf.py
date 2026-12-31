"""Batched simulator of the offshore wind farm of IMP-MARL.

It reproduces ``imp_marl.environments.owf_env.Struct_owf``. A turbine has three levels. Levels 0 and 1 can be
inspected and repaired; level 2 cannot. A turbine fails when any level fails. The components of the environment
are the controllable levels in the order of the agents of the benchmark: component ``2 w`` is level 0 and
component ``2 w + 1`` is level 1 of turbine ``w``.

Cost of a step: inspection 1 (level 0) and 4 (level 1), or 0.2 and 1 with campaign cost; repair 10 and 30; with
campaign cost 5 more in a step with any inspection or any repair of level 1. The risk part is, per turbine,
1,000 times the increase of the failure probability, or 1,000 times the new value if it decreases.

``accounting`` selects the failure probability after an inspection that enters the risk part:

* ``"official"``: the benchmark assigns the value of the inspected level to all three levels of the turbine. If
  both levels are inspected, the value of level 1 is used.
* ``"per_level"``: the value is assigned to the inspected level only.
"""
from __future__ import annotations

import functools

import numba as nb
import numpy as np

from evoim.envs._beliefs import FAST, BeliefTree, ComponentBeliefs, DamageModel
from evoim.envs.base import BatchEnv, Features, constant_field
from evoim.envs.struct import DISCOUNT, model_file

HORIZON = 20
LEVELS = 3
FAILURE_COST, REPAIR_COST, CAMPAIGN_COST = 1_000.0, (10.0, 30.0), 5.0
ACCOUNTING = ("official", "per_level")


@functools.lru_cache(maxsize=None)
def load_model() -> DamageModel:
    """Deterioration model of the benchmark with one kind per level."""
    with np.load(model_file("owf6021.npz")) as f:
        P, O, initial = f["P"], f["O"], f["belief0"]
        if not np.array_equal(P[0], P[1]) or np.ptp(P[2], axis=(1, 2)).max() > 0:
            raise ValueError("unexpected transition model: inspection must not change the damage, and a repair "
                             "must lead to one distribution")
        return DamageModel(initial=initial.copy(), repaired=P[2, :, 0, 0].copy(), transition=P[0].copy(),
                           detection=O[1, :, :, 1].copy(), no_detection=O[1, :, :, 0].copy())


@functools.lru_cache(maxsize=None)
def shared_tree() -> BeliefTree:
    """Tree used by all wind farms in this process."""
    return BeliefTree(load_model())


def fixed_level(model: DamageModel) -> np.ndarray:
    """Failure probability of level 2 at the steps 0, 1, ...; nothing can change it."""
    b = model.initial[2]
    out = [b[-1]]
    for P in model.transition[2]:
        b = P.T @ b
        out.append(b[-1])
    return np.array(out)


@nb.njit(cache=True, fastmath=FAST)
def _turbine_failure(pf, fixed, out):
    for e in range(pf.shape[0]):
        for w in range(out.shape[1]):
            out[e, w] = 1.0 - (1.0 - pf[e, 2 * w]) * (1.0 - pf[e, 2 * w + 1]) * (1.0 - fixed)


@nb.njit(cache=True, fastmath=FAST)
def _farm_cost(action, before, after, fixed, official, inspect, repair, campaign, discount, out):
    """Fill the rows inspection, repair, risk and campaign of ``out``."""
    E, farm = before.shape
    for e in range(E):
        ins0 = ins1 = rep0 = rep1 = 0
        risk = 0.0
        for w in range(farm):
            a0, a1 = action[e, 2 * w], action[e, 2 * w + 1]
            ins0 += a0 == 1
            ins1 += a1 == 1
            rep0 += a0 == 2
            rep1 += a1 == 2
            s0, s1, s2 = 1.0 - after[e, 2 * w], 1.0 - after[e, 2 * w + 1], 1.0 - fixed
            if official:
                if a1 == 1:
                    s0 = s2 = s1
                elif a0 == 1:
                    s1 = s2 = s0
            new = 1.0 - s0 * s1 * s2
            risk += new if new < before[e, w] else new - before[e, w]
        out[0, e] = discount * (inspect[0] * ins0 + inspect[1] * ins1)
        out[1, e] = discount * (repair[0] * rep0 + repair[1] * rep1)
        out[2, e] = discount * FAILURE_COST * risk
        out[3, e] = discount * campaign if ins0 + ins1 + rep1 > 0 else 0.0


class WindFarmEnv(BatchEnv):
    """``E`` episodes of a wind farm with ``turbines`` turbines, that is ``n = 2 * turbines`` components.

    ``importance`` is the derivative of the failure probability of the turbine with respect to the failure
    belief of the level, and ``pf_sys`` is the mean failure probability of a turbine. ``tree`` replaces the
    deterioration model. ``step`` accepts ``outcomes`` for the replay of recorded episodes; the argument
    ``priority`` has no effect because the benchmark has no budget.
    """

    family = "owf"

    def __init__(self, turbines: int, campaign_cost: bool = False, accounting: str = "official",
                 name: str | None = None, horizon: int = HORIZON, discount: float = DISCOUNT,
                 tree: BeliefTree | None = None, model: DamageModel | None = None):
        if accounting not in ACCOUNTING:
            raise ValueError(f"accounting must be one of {ACCOUNTING}")
        if (tree is None) != (model is None):
            raise ValueError("give both the model and its tree, or none of them")
        self.turbines, self.n = turbines, 2 * turbines
        self.campaign_cost, self.accounting = bool(campaign_cost), accounting
        self._tag = name or f"owf_{turbines}" + ("_cc" if campaign_cost else "")
        self.name = self._tag + ("_per_level" if accounting == "per_level" and name is None else "")
        self.horizon, self.discount = horizon, discount
        tree = tree or shared_tree()
        if horizon >= tree.ages:
            raise ValueError(f"the deterioration model covers {tree.ages - 1} steps")
        self.level = np.tile([0, 1], turbines)
        self.classes = ("level 0", "level 1"), self.level
        self.beliefs = ComponentBeliefs(tree, self.level)
        self.fixed = fixed_level(model or load_model())
        self.inspect = np.array([0.2, 1.0] if campaign_cost else [1.0, 4.0])
        self.repair = np.array(REPAIR_COST)
        self._features = None

    @property
    def tag(self):
        """Both accounting variants of a wind farm receive the same random numbers."""
        return self._tag

    def _reset(self):
        E = self.episodes
        self.beliefs.reset(E)
        self._failure = np.empty((E, self.turbines))
        _turbine_failure(self.beliefs.pf, self.fixed[0], self._failure)
        self._cost_inspect = constant_field(self.inspect[self.level], E, self.n)
        self._cost_repair = constant_field(self.repair[self.level], E, self.n)
        self._level = np.broadcast_to(self.level, (E, self.n))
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
        self._lazy_system = {"pf_sys": lambda: self._failure.mean(axis=1, keepdims=True)}

    def _close(self):
        for table in self._features or ():
            table.close()
        self._features = None

    def _importance(self):
        works = 1.0 - self.beliefs.pf
        out = np.empty_like(works)
        out[:, ::2], out[:, 1::2] = works[:, 1::2], works[:, ::2]
        return out * (1.0 - self.fixed[self._t])

    def features(self):
        if self._features is None:
            if self.episodes == 0 or self.done:
                raise RuntimeError("no current step: call reset first")
            assets = Features({"level": self._level, "cost_inspect": self._cost_inspect,
                               "cost_repair": self._cost_repair}, self._lazy)
            system = Features({"n": self.n, "horizon": self.horizon, "steps_left": self.horizon - self._t,
                               "discount": self.discount, "campaign_cost": self.campaign_cost}, self._lazy_system)
            self._features = assets, system
        return self._features

    def _step(self, action, priority=None, outcomes=None):
        self._close()
        b, t = self.beliefs, self._t
        last = t + 1 == self.horizon
        b.advance(action, t, last, self._key, self._stream_id, self.first, outcomes)
        out = np.empty((4, self.episodes))
        _farm_cost(action, self._failure, b.after, self.fixed[t + 1], self.accounting == "official", self.inspect,
                   self.repair, CAMPAIGN_COST if self.campaign_cost else 0.0, self.discount ** t, out)
        if not last:
            _turbine_failure(b.pf, self.fixed[t + 1], self._failure)
        parts = {"inspection": out[0], "repair": out[1], "risk": out[2]}
        if self.campaign_cost:
            parts["campaign"] = out[3]
        return parts
