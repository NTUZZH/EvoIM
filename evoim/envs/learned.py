"""Environments built on learned deterioration models.

``learned_env(setting, model)``
    The batched simulator of a setting with another deterioration model. Costs, order of the updates and beliefs are
    those of the benchmark; only the transition, inspection and initial probabilities are replaced.

``EnsembleEnv(members, kappa)``
    Runs one rule in several learned models at once, with common random numbers. To the evaluator and the tuner it
    looks like one environment with ``E`` episodes. The mean cost over a block of episodes equals the pessimistic score

        J_pess = mean over the members of J_m + kappa * standard deviation over the members of J_m,

    where J_m is the mean cost of the block in member m. The rule sees the episodes of all members as rows of one
    batch. The cost of an episode is its mean cost over the members; at the last step the part ``disagreement`` adds
    the contribution of the episode to the second term, ``kappa * sum_m z_m c_m`` with
    ``z_m = (J_m - J_mean) / ((M - 1) J_sd)``. Because sum_m z_m J_m = J_sd, the mean is exact, and paired
    differences between rules keep their meaning. The split into blocks matters only for this second term.

``DeployedEnv(true_env, belief_env)``
    The true system operated with a learned model: hidden damage, outcomes and costs come from the true simulator,
    while the features of the rule are computed with the learned model from the same actions and outcomes. An owner
    who has records only can run a rule in this way; the true beliefs are not available to him.

Random numbers. The learned environments carry the tag ``<setting>/learned``. All members share the numbers, and the
numbers differ from those of the true simulator, so a rule is never selected on the numbers it is tested with.
"""
from __future__ import annotations

import numpy as np

from evoim.envs._beliefs import BeliefTree, CommonFactorModel, CorrelatedTree, DamageModel
from evoim.envs.base import BatchEnv, Features
from evoim.envs.owf import WindFarmEnv
from evoim.envs.struct import StructEnv
from evoim.settings import Setting, get_setting

NODES, FACTOR_NODES = 50_000, 3_000                   # first capacity of the belief trees; they grow when needed


class _LearnedTag:
    """Random numbers of the learned environments."""

    @property
    def tag(self) -> str:
        return f"{self.name}/learned"


class LearnedStructEnv(_LearnedTag, StructEnv):
    pass


class LearnedWindFarmEnv(_LearnedTag, WindFarmEnv):
    pass


def belief_trees(setting: Setting, model: DamageModel, factor: CommonFactorModel | None = None) -> tuple:
    """Tables of beliefs of a learned model; several environments can share them."""
    if not setting.correlated:
        return BeliefTree(model, NODES), None
    if factor is None:
        raise ValueError("a correlated system needs a model of the common factor")
    return BeliefTree(model, NODES, start_new=False), CorrelatedTree(model, factor, FACTOR_NODES)


def learned_env(setting: Setting | str, model: DamageModel, factor: CommonFactorModel | None = None,
                trees: tuple | None = None) -> BatchEnv:
    """Simulator of a published setting with a learned deterioration model."""
    s = get_setting(setting) if isinstance(setting, str) else setting
    trees = trees or belief_trees(s, model, factor)
    if s.family == "owf":
        return LearnedWindFarmEnv(**s.options, name=s.name, tree=trees[0], model=model)
    return LearnedStructEnv(**s.options, name=s.name, trees=trees)


def point_env(ensemble) -> BatchEnv:
    """Environment of the model fitted to all histories; its beliefs are those of an owner with records only."""
    return learned_env(ensemble.setting, ensemble.point, ensemble.point_factor)


def member_envs(ensemble, fitted_beliefs: bool = False) -> list[BatchEnv]:
    """One environment per member of an ``evoim.dwm.hidden.Ensemble``.

    By default a rule sees the beliefs of the member in which it runs, as if the owner knew the model that the assets
    follow. With ``fitted_beliefs`` it sees the beliefs of the model fitted to all histories in every member, as
    in the later use: the assets follow one model and the owner believes in another one.
    """
    setting = get_setting(ensemble.setting)
    factors = ensemble.factors or [None] * len(ensemble.members)
    out = [learned_env(setting, m, f) for m, f in zip(ensemble.members, factors)]
    if fitted_beliefs:
        trees = belief_trees(setting, ensemble.point, ensemble.point_factor)
        out = [DeployedEnv(e, learned_env(setting, ensemble.point, ensemble.point_factor, trees)) for e in out]
    return out


def pessimistic(costs: np.ndarray, kappa: float) -> tuple[float, float, float]:
    """``(J_pess, J_mean, J_sd)`` from the mean costs of a rule in the members."""
    costs = np.asarray(costs, float)
    mean, sd = float(costs.mean()), float(costs.std(ddof=1)) if costs.size > 1 else 0.0
    return mean + kappa * sd, mean, sd


def spread_weights(costs: np.ndarray) -> np.ndarray:
    """Weights ``z_m`` with ``sum(z * J) = J_sd`` for the mean costs ``J`` of the members."""
    gap = np.asarray(costs, float) - np.mean(costs)
    square = float((gap ** 2).sum())
    return gap / np.sqrt(square * (gap.size - 1)) if square > 0 else np.zeros(gap.size)


class EnsembleEnv(BatchEnv):
    """Several environments of one setting that a rule acts on at the same time."""

    def __init__(self, members: list[BatchEnv], kappa: float = 1.0):
        first = members[0]
        for name in ("name", "n", "horizon", "discount", "actions", "tag"):
            if any(getattr(m, name) != getattr(first, name) for m in members):
                raise ValueError(f"the members differ in {name}")
        if kappa < 0:
            raise ValueError("kappa must not be negative")
        self.members, self.kappa = list(members), float(kappa)
        self.name, self.family, self.n, self.horizon = first.name, first.family, first.n, first.horizon
        self.discount, self.actions = first.discount, first.actions
        self._features = None

    @property
    def tag(self):
        return self.members[0].tag

    def reset(self, episodes, stream, first=0):
        super().reset(episodes, stream, first)
        self.block = int(episodes)
        self.episodes = self.block * len(self.members)            # rows of the batch the rule sees
        for m in self.members:
            m.reset(episodes, stream, first)
        self.costs = np.zeros((len(self.members), self.block))
        self._constant: dict = {}
        self._features = None

    def _reset(self):
        pass

    def _join(self, tables, name):
        value = tables[0][name]
        if not isinstance(value, np.ndarray):
            return value
        if name in self._constant:
            return self._constant[name]
        joined = np.concatenate([t[name] for t in tables])
        if name in ("level", "cost_inspect", "cost_repair"):
            joined.flags.writeable = False
            self._constant[name] = joined
        return joined

    def features(self):
        if self._features is None:
            pairs = [m.features() for m in self.members]
            self._features = tuple(
                Features({}, {name: (lambda name=name, tables=tables: self._join(tables, name)) for name in tables[0]})
                for tables in ([p[0] for p in pairs], [p[1] for p in pairs]))
        return self._features

    def _step(self, action, priority=None):
        for table in self._features or ():
            table.close()
        self._features = None
        size, parts = self.block, {}
        for j, m in enumerate(self.members):
            for name, value in m.step(action[j * size:(j + 1) * size]).items():
                self.costs[j] += value
                parts[name] = parts.get(name, 0.0) + value / len(self.members)
        if self._t + 1 == self.horizon and self.kappa > 0:
            parts["disagreement"] = self.kappa * spread_weights(self.costs.mean(1)) @ self.costs
        return parts


class DeployedEnv(BatchEnv):
    """The true system, observed through the beliefs of a learned model."""

    def __init__(self, true_env: BatchEnv, belief_env: BatchEnv):
        if (true_env.n, true_env.horizon) != (belief_env.n, belief_env.horizon):
            raise ValueError("the two environments describe different systems")
        self.true, self.belief = true_env, belief_env
        for name in ("name", "family", "n", "horizon", "discount", "actions", "classes"):
            setattr(self, name, getattr(true_env, name))

    @property
    def tag(self):
        return self.true.tag

    def reset(self, episodes, stream, first=0):
        super().reset(episodes, stream, first)
        self.true.reset(episodes, stream, first)
        self.belief.reset(episodes, stream, first)

    def _reset(self):
        pass

    def features(self):
        return self.belief.features()

    def _step(self, action, priority=None):
        parts = self.true.step(action)
        self.belief.step(action, outcomes=self.true.beliefs.outcome)
        return parts
