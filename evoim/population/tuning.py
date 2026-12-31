"""One set of constants for several systems.

``Population`` stands in for an environment in ``evoim.tuner.tune``. The cost of episode ``e`` is the mean over the
systems of (cost of episode ``e`` in the system / norm of the system), so the tuner minimizes the mean normalized cost
and compares candidates on common random numbers in every system.
"""
from __future__ import annotations

import numpy as np

from evoim import tuner
from evoim.evaluator import EvalResult, evaluate


class Population:
    """Environments with one positive norm per system."""

    def __init__(self, envs, norms):
        self.envs, self.norms = list(envs), np.asarray(norms, dtype=float)
        if len(self.envs) != self.norms.size or not (self.norms > 0).all():
            raise ValueError("one positive norm per system is needed")
        self.n = sum(env.n for env in self.envs)       # used by the tuner to decide on racing

    def evaluate(self, rule, constants, episodes, stream="search", first=0, limits=None) -> EvalResult:
        total, seconds = np.zeros(episodes), 0.0
        for env, norm in zip(self.envs, self.norms):
            result = evaluate(rule, constants, env, episodes, stream, first, limits=limits)
            total += result.cost / norm
            seconds += result.seconds
        return EvalResult(total / len(self.envs), {}, seconds)


def _evaluate(rule, constants, population, episodes, stream="search", first=0, limits=None):
    return population.evaluate(rule, constants, episodes, stream, first, limits)


def tune_population(program, population: Population, starts, **options):
    """``evoim.tuner.tune`` with the mean normalized cost of a population as the objective."""
    return tuner.tune(program, population, starts, evaluate=_evaluate, **options)
