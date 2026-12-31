"""Simulators of the systems of a population: other prices, deterioration models and additional features.

``StructSystem`` and ``FarmSystem`` extend the simulators of the benchmark. The prices of the benchmark are replaced by
scaling the cost parts of a step, so a system with the benchmark prices returns identical costs. Additional fields:

* assets: ``cost_failure``, ``risk_next``, ``shared_risk`` and, for every lookahead of ``LOOKAHEADS``,
  ``risk_wait_<h>``, ``repair_gain_<h>``, ``inspection_value_<h>`` (see ``quantities.py``);
* system: ``campaign_price``.
"""
from __future__ import annotations

import csv
from dataclasses import asdict, dataclass, fields

import numpy as np

from evoim.envs import owf, struct
from evoim.envs._beliefs import BeliefTree, k_out_of_n_failure, k_out_of_n_importance
from evoim.envs.base import constant_field
from evoim.population import quantities as qt
from evoim.population.models import altered_model

LOOKAHEADS = {"3": 3, "6": 6, "12": 12, "all": 10 ** 6}
NODES = 50_000


@dataclass(frozen=True)
class System:
    """Description of one system. ``k`` is 0 for wind farms."""

    name: str
    family: str                        # "struct_uc" or "owf"
    n: int
    k: int
    campaign: bool
    inspect_factor: float = 1.0        # multiplies the inspection prices of the benchmark
    failure_factor: float = 1.0
    campaign_factor: float = 1.0
    speed: float = 1.0
    detection: float = 1.0
    group: str = ""                    # "train", "test" or "benchmark"
    stratum: str = ""

    def make_env(self):
        return (FarmSystem if self.family == "owf" else StructSystem)(self)


class _Quantities:
    """Prices and decision quantities on top of a simulator of the benchmark."""

    def _setup(self, system: System, model, base_failure: float, repair):
        self.system = system
        self.failure_price = base_failure * system.failure_factor
        self.campaign_price = struct.CAMPAIGN_COST * system.campaign_factor if system.campaign else 0.0
        self.look = qt.Lookahead(self.beliefs.tree, model)
        self.kinds = self.beliefs.kinds
        self.repair_price = np.broadcast_to(np.asarray(repair, dtype=float), (self.n,)).copy()

    def _reset(self):
        super()._reset()
        self._cost_failure = constant_field(self.failure_price, self.episodes, self.n)
        self._lazy["cost_failure"] = lambda: self._cost_failure
        self._lazy["risk_next"] = self._risk_next
        self._lazy["shared_risk"] = self._shared
        for name, h in LOOKAHEADS.items():
            self._lazy[f"risk_wait_{name}"] = lambda h=h: self._wait(h)
            self._lazy[f"repair_gain_{name}"] = lambda h=h: self._gain(h)
            self._lazy[f"inspection_value_{name}"] = lambda h=h: self._value(h)
        self._lazy_system["campaign_price"] = lambda: self.campaign_price
        self._cache = {}

    def _close(self):
        super()._close()
        self._cache = {}

    def _step(self, action, priority=None, **options):
        parts = super()._step(action, priority, **options)
        parts["risk"] = parts["risk"] * self.system.failure_factor
        if "campaign" in parts:
            parts["campaign"] = parts["campaign"] * self.system.campaign_factor
        return parts

    # beliefs and importance h steps ahead without action; h = 0 is now
    def _steps(self, h):
        return min(h, self.horizon - self._t)

    def _ahead(self, h):
        key = "look", h
        if key not in self._cache:
            self._cache[key] = self.look.beliefs(self.beliefs.node, h)
        return self._cache[key]

    def _derivative(self, h):
        key = "importance", h
        if key not in self._cache:
            pf = self.beliefs.pf if h == 0 else self.beliefs.pf_next if h == 1 else self._ahead(h)[0]
            self._cache[key] = self._importance_at(pf, self._t + h)
        return self._cache[key]

    def _new(self, h):
        return self.look.renewed[self.kinds, max(h, 0)]

    def _risk_next(self):
        return self.failure_price * self._derivative(0) * (self.beliefs.pf_next - self.beliefs.pf)

    def _wait(self, h):
        h = self._steps(h)
        return self.failure_price * (self._derivative(h) * self._ahead(h)[0] - self._derivative(0) * self.beliefs.pf)

    def _gain(self, h):
        h = self._steps(h)
        out = np.empty((self.episodes, self.n))
        qt.repair_gain(self.failure_price, self.beliefs.pf, self._derivative(0), self._ahead(h)[0], self._derivative(h),
                       self._new(0), self._new(h - 1), out)
        return out

    def _value(self, h):
        h = self._steps(h)
        if h < 2:                                      # no step is left in which the outcome could be used
            return np.zeros((self.episodes, self.n))
        out = np.empty((self.episodes, self.n))
        qt.inspection_value(self.failure_price, self.repair_price, self._ahead(h), self.beliefs.pf_next,
                            self.beliefs.p_detect, self._derivative(1), self._derivative(h), self._new(0),
                            self._new(h - 2), out)
        return out

    def _shared(self):
        now = self._failure_at(self.beliefs.pf, self._t)
        without = now - self._derivative(0) * (self.beliefs.pf - self._new(0))
        ahead = self._failure_at(self.beliefs.pf_next, self._t + 1) - self._derivative(1) * (self.beliefs.pf_next
                                                                                          - self._new(0))
        return self.failure_price * np.where(ahead < now, without, without - now)


class StructSystem(_Quantities, struct.StructEnv):
    def __init__(self, system: System):
        base = struct.load_model(False)[0]
        altered = system.speed != 1.0 or system.detection != 1.0
        model = altered_model(base, system.speed, system.detection) if altered else base
        super().__init__(system.n, system.k, False, system.campaign, name=system.name,
                         trees=(BeliefTree(model, NODES), None))
        self.cost_inspect = self.cost_inspect * system.inspect_factor
        self._setup(system, model, struct.FAILURE_COST, struct.REPAIR_COST)

    def _importance_at(self, pf, t):
        out = np.empty_like(pf)
        k_out_of_n_importance(pf, self.k, out)
        return out

    def _failure_at(self, pf, t):
        out = np.empty(pf.shape[0])
        k_out_of_n_failure(pf, self.k, out)
        return out[:, None]


class FarmSystem(_Quantities, owf.WindFarmEnv):
    def __init__(self, system: System):
        base = owf.load_model()
        altered = system.speed != 1.0 or system.detection != 1.0
        model = altered_model(base, system.speed, system.detection) if altered else base
        super().__init__(system.n // 2, system.campaign, "per_level", name=system.name, tree=BeliefTree(model, NODES),
                         model=model)
        self.inspect = self.inspect * system.inspect_factor
        self._setup(system, model, owf.FAILURE_COST, self.repair[self.level])

    def _importance_at(self, pf, t):
        out = np.empty_like(pf)
        out[:, ::2], out[:, 1::2] = 1.0 - pf[:, 1::2], 1.0 - pf[:, ::2]
        return out * (1.0 - self.fixed[t])

    def _failure_at(self, pf, t):
        out = np.empty((pf.shape[0], self.turbines))
        owf._turbine_failure(pf, self.fixed[t], out)
        return np.repeat(out, 2, axis=1)


# ------------------------------------------------------------------------------------------ files
def write_systems(path, systems) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, [x.name for x in fields(System)])
        w.writeheader()
        w.writerows(asdict(s) for s in systems)


def read_systems(path) -> list[System]:
    cast = {"int": int, "float": float, "str": str, "bool": lambda v: v == "True"}
    with open(path, newline="") as f:
        return [System(**{x.name: cast[x.type](row[x.name]) for x in fields(System)}) for row in csv.DictReader(f)]
