"""Evaluation of a rule with the unmodified environments of IMP-MARL.

The official environment simulates one episode at a time. ``OfficialEnv`` presents its beliefs to a rule in the
format of ``evoim/envs/base.py`` with ``E = 1``. ``evaluate_official`` returns the cost of every episode and is the
source of the final numbers.

The environment draws each inspection outcome with ``numpy.random.choice``. Two sources of random numbers exist:

* ``draws="stream"`` (default): ``numpy.random.choice`` is replaced during a step by a function that returns
  "detection" if ``u < p``, where ``p`` is the probability passed by the environment and ``u`` is the number of
  this episode, step and component in the shared streams. An episode therefore sees the same numbers under every
  rule, and it can be compared with the same episode of the batched simulator.
* ``draws="numpy"``: the generator of numpy is used as it is, seeded once per episode.
"""
from __future__ import annotations

import sys
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np

from evoim.envs._beliefs import MIN_DETECTION, k_out_of_n_importance
from evoim.envs.base import INSPECT, NOT_INSPECTED, REPAIR, BatchEnv, Features, uniform_at
from evoim.envs.owf import REPAIR_COST as REPAIR_COST_FARM
from evoim.envs.struct import REPAIR_COST, third_party
from evoim.settings import Setting, get_setting

LEVELS = 3
DRAWS = ("stream", "numpy")


def official_classes() -> tuple:
    """The classes ``Struct`` and ``Struct_owf`` of the benchmark, imported without writing into its folder."""
    path = str(third_party("imp_marl"))
    if path not in sys.path:
        sys.path.append(path)
    before, sys.dont_write_bytecode = sys.dont_write_bytecode, True
    try:
        from imp_marl.environments.owf_env import Struct_owf
        from imp_marl.environments.struct_env import Struct
    finally:
        sys.dont_write_bytecode = before
    return Struct, Struct_owf


def _snap(x: np.ndarray, tolerance: float = 1e-11) -> np.ndarray:
    """Give one value to entries that differ by rounding only.

    Components with the same history have the same belief. The matrix products of the official code can return
    values that differ in the last digit, which would make the order of equal components arbitrary.
    """
    flat = x.reshape(-1)
    order = np.argsort(flat, kind="stable")
    y = flat[order]
    new_group = np.empty(y.size, dtype=bool)
    new_group[0] = True
    new_group[1:] = np.diff(y) > tolerance * np.abs(y[1:])
    out = np.empty_like(y)
    out[order] = y[new_group][np.cumsum(new_group) - 1]
    return out.reshape(x.shape)


@contextmanager
def _choice_from_stream(numbers: list):
    """Let ``numpy.random.choice`` take its random numbers from a list."""
    original = np.random.choice
    waiting = iter(numbers)

    def choice(a, size=None, replace=True, p=None):
        if len(a) != 2 or size is not None or p is None:
            raise RuntimeError("unexpected use of numpy.random.choice in the official environment")
        u = next(waiting, None)
        if u is None:
            raise RuntimeError("the official environment drew more outcomes than expected")
        return a[1] if u < p[1] else a[0]

    np.random.choice = choice
    try:
        yield
    finally:
        np.random.choice = original
    if next(waiting, None) is not None:
        raise RuntimeError("the official environment drew fewer outcomes than expected")


class OfficialEnv(BatchEnv):
    """One official environment behind the interface of the batched environments, for ``episodes = 1``."""

    def __init__(self, setting: Setting | str, draws: str = "stream"):
        s = get_setting(setting) if isinstance(setting, str) else setting
        if s.family not in ("struct_uc", "struct_c", "owf") or s.options.get("accounting", "official") != "official":
            raise ValueError(f"{s.name} has no official IMP-MARL environment")
        if draws not in DRAWS:
            raise ValueError(f"draws must be one of {DRAWS}")
        Struct, Struct_owf = official_classes()
        self.setting, self.draws = s, draws
        self.name, self.family, self.n, self.horizon, self.discount = s.name, s.family, s.n, s.horizon, s.discount
        self.farm = s.family == "owf"
        if self.farm:
            self.env = Struct_owf({"n_owt": s.units, "lev": LEVELS, "discount_reward": s.discount,
                                   "campaign_cost": s.campaign_cost})
            self.level = np.tile([0, 1], s.units)
            cost_inspect = np.array([0.2, 1.0] if s.campaign_cost else [1.0, 4.0])[self.level]
            cost_repair = np.array(REPAIR_COST_FARM)[self.level]
        else:
            self.env = Struct({"n_comp": s.n, "k_comp": s.k, "discount_reward": s.discount,
                               "env_correlation": s.correlated, "campaign_cost": s.campaign_cost})
            self.level = np.zeros(s.n, dtype=int)
            cost_inspect = np.full(s.n, 0.2 if s.campaign_cost else 1.0)
            cost_repair = np.full(s.n, REPAIR_COST)
        self.agents = self.env.agent_list
        if len(self.agents) != self.n or self.env.ep_length != self.horizon:
            raise ValueError(f"the registry entry of {s.name} does not match the official environment")
        self._constant = {"cost_inspect": cost_inspect[None], "cost_repair": cost_repair[None]}
        if self.farm:
            self._constant["level"] = self.level[None]
        self.inspections = self.repairs = 0

    # -------------------------------------------------------------------------------------- official state
    def _belief(self) -> np.ndarray:
        """Damage distribution of the controlled components, shape (n, S)."""
        b = self.env.damage_proba
        return b[:, :-1].reshape(self.n, -1) if self.farm else b

    def _age(self) -> np.ndarray:
        d = self.env.d_rate
        return d[:, :-1].reshape(self.n) if self.farm else d[:, 0]

    def _transition(self, i: int, age: int) -> np.ndarray:
        P = self.env.transition_model
        return P[0, self.level[i], age] if self.farm else P[0, age]

    def _next(self) -> np.ndarray:
        """Damage distribution after one more step without action, shape (n, S)."""
        b, age, out = self._belief(), self._age(), np.empty((self.n, self.env.proba_size))
        for i in range(self.n):
            if self.family == "struct_c":
                out[i] = self.env.alphas @ (self.env.damage_proba_correlated[i] @ self._transition(i, age[i]))
            else:
                out[i] = b[i] @ self._transition(i, age[i])
        return out

    def _detection(self) -> np.ndarray:
        O = self.env.inspection_model[1]
        clear = O[self.level, :, 0] if self.farm else np.broadcast_to(O[:, 0], (self.n, O.shape[0]))
        p = 1.0 - (self._ahead() * clear).sum(axis=1)
        return np.where(p < MIN_DETECTION, 0.0, p)

    def _ahead(self) -> np.ndarray:
        if self._next_belief is None:
            self._next_belief = self._next()
        return self._next_belief

    def _importance(self) -> np.ndarray:
        if self.farm:
            works = 1.0 - self.env.damage_proba[:, :, -1]
            return np.stack([works[:, 1] * works[:, 2], works[:, 0] * works[:, 2]], axis=1).reshape(self.n)
        out = np.empty((1, self.n))
        k_out_of_n_importance(np.ascontiguousarray(self._belief()[:, -1])[None], self.setting.k, out)
        return out[0]

    def _failure(self) -> float:
        if self.farm:
            return float(self.env.pf_sys(self.env.damage_proba[:, :, -1]).mean())
        return float(self.env.pf_sys(self._belief()[:, -1], self.setting.k))

    # -------------------------------------------------------------------------------------- interface
    def _reset(self):
        if self.episodes != 1:
            raise ValueError("the official environment simulates one episode at a time")
        if self.draws == "numpy":
            seed = [int(self._key) & 0xFFFFFFFF, int(self._key) >> 32, self._stream_id, self.first]
            np.random.seed(seed)
        self.env.reset()
        self._outcome = np.full(self.n, NOT_INSPECTED)
        self._seen = np.zeros(self.n, dtype=int)
        self._next_belief = None
        self.inspections = self.repairs = 0

    def features(self):
        size = self.env.proba_size - 1
        row = lambda f: lambda: _snap(np.asarray(f(), dtype=float))[None]
        assets = Features({**self._constant, "last_outcome": self._outcome[None].copy(),
                           "steps_since_inspection": (self._t - self._seen)[None],
                           "steps_since_repair": self._age().astype(int)[None]},
                          {"pf": row(lambda: self._belief()[:, -1]),
                           "pf_next": row(lambda: self._ahead()[:, -1]),
                           "p_detect": row(self._detection),
                           "cond_mean": row(lambda: self._belief() @ (np.arange(size + 1) / size)),
                           "importance": row(self._importance)})
        lazy = {"pf_sys": lambda: np.array([[self._failure()]])}
        if self.family == "struct_c":
            bins = self.env.alpha_size
            lazy["common_factor"] = lambda: np.array([[self.env.alphas @ (np.arange(bins) / (bins - 1.0))]])
        system = {"n": self.n, "horizon": self.horizon, "steps_left": self.horizon - self._t,
                  "discount": self.discount, "campaign_cost": self.setting.campaign_cost}
        if not self.farm:
            system["k"] = self.setting.k
        return assets, Features(system, lazy)

    def _step(self, action, priority=None):
        a, t = action[0], self._t
        request = dict(zip(self.agents, a.tolist()))
        if self.draws == "stream":
            inspected = np.flatnonzero(a == INSPECT)
            numbers = [] if inspected.size == 0 else [
                uniform_at(self._key, self._stream_id, self.first, t * self.n + int(i))
                for i in inspected if self._detection()[i] > 0.0]
            with _choice_from_stream(numbers):
                _, reward, done, info = self.env.step(request)
        else:
            _, reward, done, info = self.env.step(request)
        outcome = info[:, :-1].reshape(self.n) if self.farm else info["inspection"]
        # the correlated system reports 0 instead of 2 for components that were not inspected
        self._outcome = np.where(a == INSPECT, outcome, NOT_INSPECTED).astype(int)
        self._seen[a == INSPECT] = t + 1
        self._next_belief = None
        self.inspections += int((a == INSPECT).sum())
        self.repairs += int((a == REPAIR).sum())
        return {"total": np.array([-reward[self.agents[0]]])}


@dataclass
class OfficialResult:
    """Costs of one rule in the official environment."""

    setting: str
    stream: str
    first: int
    draws: str
    cost: np.ndarray                 # (episodes,), discounted cost
    inspections: np.ndarray          # (episodes,), number of inspections
    repairs: np.ndarray              # (episodes,), number of repairs

    @property
    def mean(self) -> float:
        return float(self.cost.mean())

    @property
    def se(self) -> float:
        return float(self.cost.std(ddof=1) / np.sqrt(self.cost.size)) if self.cost.size > 1 else float("nan")


def _as_rule(program, constants):
    """Function (assets, system, t) -> (action, priority) and a function that clears the memory."""
    if callable(program) and not hasattr(program, "start"):
        memory: dict = {}
        return (lambda assets, system, t: program(assets, system, t, memory, dict(constants or {}))), memory.clear
    from evoim.evaluator import Rule
    rule = program if isinstance(program, Rule) else Rule(program, constants)
    return rule, rule.start


def evaluate_official(program, constants: dict | None, setting: str, episodes: int, stream: str = "score",
                      first: int = 0, draws: str = "stream") -> OfficialResult:
    """Simulate episodes ``first`` to ``first + episodes - 1`` of a stream with the official code.

    The test stream is for the final evaluation only, so it has to be named.

    ``program`` is the text of a policy program, a loaded ``Program``, a ``Rule`` or a function
    ``policy(assets, system, t, memory, c)``. Long runs can be split over processes with ``first``.
    """
    env = OfficialEnv(setting, draws)
    rule, restart = _as_rule(program, constants)
    cost, inspections, repairs = np.zeros(episodes), np.zeros(episodes, int), np.zeros(episodes, int)
    for e in range(episodes):
        env.reset(1, stream, first + e)
        restart()
        while not env.done:
            assets, system = env.features()
            action, priority = rule(assets, system, env.t)
            cost[e] += env.step(action, priority)["total"][0]
        inspections[e], repairs[e] = env.inspections, env.repairs
    return OfficialResult(env.name, stream, first, draws, cost, inspections, repairs)
