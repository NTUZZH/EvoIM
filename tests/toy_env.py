"""A small maintenance problem with a belief in closed form, for tests of the evaluator core.

Every component is intact or damaged. An intact component becomes damaged with probability ``rate`` per
step. An inspection detects damage with probability ``detect`` and gives no false alarm. A repair returns
the component to the intact state. The risk cost of a step is ``failure_cost`` times the probability that
more than ``n - k`` components are damaged (here k = n: any damaged component). With a budget, requests
are funded in the order of priority until the budget of the current period is spent.
"""

from __future__ import annotations

import numpy as np

from evoim.envs.base import BatchEnv, uniforms


class ToyEnv(BatchEnv):
    """Batched toy environment with the interface of ``evoim/envs/base.py``."""

    family = "toy"

    def __init__(self, n=4, horizon=20, rate=0.03, detect=0.8, cost_inspect=1.0, cost_repair=20.0,
                 failure_cost=60.0, campaign=0.0, budget=None, period=5, discount=0.95):
        self.name = f"toy_{n}"
        self.n, self.horizon, self.discount = n, horizon, discount
        self.rate, self.detect = rate, detect
        self.cost_inspect, self.cost_repair = cost_inspect, cost_repair
        self.failure_cost, self.campaign = failure_cost, campaign
        self.budget, self.period = budget, period

    def _reset(self):
        shape = (self.episodes, self.n)
        self._u = uniforms(self.tag, self.stream, self.first, self.episodes, (self.horizon, self.n))
        self._pf = np.full(shape, self.rate)
        self._outcome = np.full(shape, 2)
        self._since_inspection = np.zeros(shape, dtype=np.int64)
        self._since_repair = np.zeros(shape, dtype=np.int64)
        self._left = np.full((self.episodes, 1), np.inf if self.budget is None else float(self.budget))
        self.info = {}

    def _next(self, pf):
        return pf + (1.0 - pf) * self.rate

    def features(self):
        pf = self._pf
        pf_next = self._next(pf)
        intact = 1.0 - pf
        pf_sys = 1.0 - intact.prod(axis=1, keepdims=True)
        assets = {
            "pf": pf,
            "pf_next": pf_next,
            "p_detect": pf_next * self.detect,
            "cond_mean": pf,
            "last_outcome": self._outcome,
            "steps_since_inspection": self._since_inspection,
            "steps_since_repair": self._since_repair,
            "importance": np.stack([np.delete(intact, i, axis=1).prod(axis=1) for i in range(self.n)], axis=1),
            "cost_inspect": np.full(pf.shape, self.cost_inspect),
            "cost_repair": np.full(pf.shape, self.cost_repair),
        }
        system = {
            "n": self.n, "k": self.n, "pf_sys": pf_sys, "horizon": self.horizon,
            "steps_left": self.horizon - self._t, "discount": self.discount,
            "campaign_cost": self.campaign > 0,
        }
        if self.budget is not None:
            system["budget_remaining"] = self._left
            system["steps_until_renewal"] = self.period - self._t % self.period
        return assets, system

    def _dispatch(self, action, priority):
        if self.budget is None:
            return action
        price = np.choose(action, [0.0, self.cost_inspect, self.cost_repair])
        order = np.argsort(-priority, axis=1, kind="stable")
        funded = np.zeros(action.shape, dtype=bool)
        left = self._left[:, 0].copy()
        rows = np.arange(action.shape[0])
        for j in range(self.n):
            i = order[:, j]
            ok = price[rows, i] <= left
            left = left - np.where(ok, price[rows, i], 0.0)
            funded[rows, i] = ok
        self._left = left[:, None]
        return np.where(funded, action, 0)

    def _step(self, action, priority):
        before = self._left
        action = self._dispatch(action, priority)
        if self.budget is not None:
            self.info = {"executed": action, "spending": (before - self._left)[:, 0]}
        scale = self.discount ** self._t
        inspect, repair = action == 1, action == 2

        pf = np.where(repair, self.rate, self._next(self._pf))
        p_hit = pf * self.detect
        hit = inspect & (self._u[:, self._t] < p_hit)
        pf = np.where(inspect, np.where(hit, 1.0, (pf - p_hit) / (1.0 - p_hit)), pf)

        self._pf = pf
        self._outcome = np.where(inspect, np.where(hit, 1, 0), 2)
        self._since_inspection = np.where(inspect, 0, self._since_inspection + 1)
        self._since_repair = np.where(repair, 0, self._since_repair + 1)
        if self.budget is not None and (self._t + 1) % self.period == 0:
            self._left = np.full_like(self._left, float(self.budget))

        parts = {
            "inspection": scale * self.cost_inspect * inspect.sum(axis=1),
            "repair": scale * self.cost_repair * repair.sum(axis=1),
            "risk": scale * self.failure_cost * (1.0 - (1.0 - pf).prod(axis=1)),
        }
        if self.campaign > 0:
            parts["campaign"] = scale * self.campaign * (action > 0).any(axis=1)
        return parts


HEURISTIC = '''
PARAMS = {"interval": (3, 1, 19, "int"), "m": (4, 1, 4, "int")}

def policy(assets, system, t, memory, c):
    due = (t > 0) and (t % c["interval"] == 0)
    chosen = top(assets["pf"], c["m"])
    action = np.where(chosen & due, INSPECT, NO_ACTION)
    action = np.where(assets["last_outcome"] == 1, REPAIR, action)
    return action, assets["pf"]
'''

THRESHOLD = '''
PARAMS = {
    "ins": (0.05, 1e-3, 0.9, "log"),
    "rep": (0.5, 1e-2, 1.0, "log"),
    "stop": (2, 0, 10, "int"),
}

def policy(assets, system, t, memory, c):
    # repair damaged components, inspect uncertain ones
    pf = assets["pf"]
    repair = (pf > c["rep"]) & (system["steps_left"] > c["stop"])
    inspect = (pf > c["ins"]) & (system["steps_left"] > c["stop"])
    action = np.where(repair, REPAIR, np.where(inspect, INSPECT, NO_ACTION))
    return action, pf
'''
