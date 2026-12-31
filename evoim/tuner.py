"""Tuning of the constants of a rule with CMA-ES.

All candidates of a run see the same episodes of the search stream (common random numbers). The search works
in unit coordinates: constants on a log scale are searched in the logarithm, integers are rounded, and every
candidate is rounded to the printed precision before it is simulated.

Order of the search, for ``starts_count`` runs of ``evaluations`` candidates each:

1. The given starting points (constants proposed in the program, constants inherited from the parent) are
   compared with a quasi-random design over the bounds. The design takes ``DESIGN_SHARE`` of the evaluations.
2. One CMA-ES run (population 12) begins at each of the best points, with the remaining evaluations. Good
   proposed or inherited constants therefore stay the starting points; poor ones are replaced.
3. The best candidates, the centers of the final search distributions and the given starting points are
   compared on fresh episodes of the search stream, because the lowest cost on the tuning episodes is biased
   downwards.

Racing: the candidates of one generation are first compared on a quarter of the episodes, then on half of
them, but never on fewer than ``RACE_MIN_EPISODES``. A candidate leaves the race when it is worse than the last
member of the elite (the best half of the generation) by more than ``RACE_Z`` standard errors of the paired
difference. CMA-ES uses only the order of the candidates; a candidate that left the race is ranked with its
paired estimate. A simulation has a fixed effort per step beside the effort per episode, so racing saves time
only when the simulated batch is large; ``race_by_default`` decides from the size of the setting. The rule
"2 standard errors, at least 50 episodes" raised the tuned cost of ``struct_uc_5`` by 1.4% and was given up.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import cma
import numpy as np
from scipy.stats import qmc

from evoim.envs.base import BatchEnv
from evoim.evaluator import Rule, evaluate
from evoim.program import Program, ProgramError
from evoim.sandbox import Limits

POPULATION = 12
STEP = 0.2                       # initial standard deviation in unit coordinates
RACE_FRACTIONS = (0.25, 0.5)
RACE_Z = 3.0
RACE_MIN_EPISODES = 100          # no candidate leaves the race before this number of episodes
RACE_CELLS = 10_000              # episodes x components from which racing saves time
DESIGN_SHARE = 1 / 3             # share of the evaluations for the quasi-random design
FINALISTS = 4                    # best candidates that enter the final comparison
FINAL_EPISODES = 2000            # episodes of the final comparison


def race_by_default(env: BatchEnv, episodes: int) -> bool:
    """Racing saves time for large batches only; small ones are dominated by the fixed effort per step."""
    return episodes * env.n >= RACE_CELLS


@dataclass
class TuneResult:
    """Tuned constants and the effort spent."""

    constants: dict
    cost: float                          # mean on the episodes of the final comparison
    evaluations: int                     # candidates proposed, repeated ones included
    episodes: int                        # episodes simulated
    distinct: int                        # different candidates simulated
    finalists: list = field(default_factory=list)      # (constants, cost), best first
    history: list = field(default_factory=list)        # best tuning cost after each generation


class _Objective:
    """Per-episode costs of candidates on the tuning episodes, with racing and a cache."""

    def __init__(self, program: Program, env: BatchEnv, episodes: int, racing: bool, limits: Limits | None,
                 simulate=None):
        self.program, self.env = program, env
        self.simulate = simulate or evaluate
        self.rule = Rule(program, None, limits)
        self.episodes, self.racing = episodes, racing
        self.names = list(program.params)
        self.costs: dict[tuple, np.ndarray] = {}         # candidate -> costs of its first episodes
        self.simulated = 0
        self.proposed = 0

    def key(self, constants: dict) -> tuple:
        return tuple(constants[name] for name in self.names)

    def _run(self, key: tuple, first: int, count: int) -> np.ndarray:
        self.simulated += count
        self.rule.constants = dict(zip(self.names, key))
        try:
            return self.simulate(self.rule, None, self.env, count, "search", first).cost
        except ProgramError:
            return np.full(count, np.inf)                # this combination of constants does not work

    def _extend(self, key: tuple, upto: int) -> np.ndarray:
        have = self.costs.get(key)
        if have is None:
            have = self.costs[key] = self._run(key, 0, upto)
        elif have.size < upto:
            have = self.costs[key] = np.concatenate([have, self._run(key, have.size, upto - have.size)])
        return have

    def full(self) -> dict[tuple, float]:
        """Mean cost of every candidate that has seen all tuning episodes."""
        return {k: float(c.mean()) for k, c in self.costs.items() if c.size == self.episodes}

    def rank(self, keys: list[tuple], elite: int) -> list[float]:
        """Values of the candidates of one generation; exact for the elite, estimates for the others."""
        self.proposed += len(keys)
        running = list(dict.fromkeys(keys))
        estimate: dict[tuple, tuple] = {}
        if self.racing and len(running) > elite:
            for fraction in RACE_FRACTIONS:
                upto = int(round(fraction * self.episodes))
                if upto < RACE_MIN_EPISODES or len(running) <= elite:
                    continue
                part = {k: self._extend(k, upto)[:upto] for k in running}
                order = sorted(running, key=lambda k: part[k].mean())
                bar = order[elite - 1]
                for k in order[elite:]:
                    gap = part[k] - part[bar] if np.isfinite(part[bar]).all() else np.zeros(upto)
                    mean = gap.mean()
                    if not np.isfinite(mean) or mean > max(0.0, RACE_Z * gap.std(ddof=1) / np.sqrt(upto)):
                        running.remove(k)
                        estimate[k] = (bar, float(mean))
        value = {k: float(self._extend(k, self.episodes).mean()) for k in running}
        for k, (bar, gap) in estimate.items():
            base = value[bar] if bar in value else value[max(value, key=value.get)]
            value[k] = base + gap
        finite = [v for v in value.values() if np.isfinite(v)]
        worst = 2.0 * max(finite) + 1.0 if finite else 1.0
        return [value[k] if np.isfinite(value[k]) else worst for k in keys]


def _enumerate(program: Program, limit: int):
    """All combinations when every constant is an integer and there are at most ``limit`` of them."""
    size = 1
    for p in program.params.values():
        if p.scale != "int":
            return None
        size *= int(p.high - p.low) + 1
        if size > limit:
            return None
    grids = np.meshgrid(*[np.arange(p.low, p.high + 1) for p in program.params.values()], indexing="ij")
    return [tuple(int(v) for v in row) for row in np.stack([g.reshape(-1) for g in grids], axis=1)]


def _search(objective: _Objective, start: np.ndarray, evaluations: int, seed: int, step: float, history: list):
    """One CMA-ES run from ``start`` (unit coordinates). Returns the center of the last distribution."""
    params = list(objective.program.params.values())
    dim = len(params)
    size = max(dim, 2)                                    # cma needs two dimensions; the extra one is unused
    x0 = np.full(size, 0.5)
    x0[:dim] = np.clip(start, 0.02, 0.98)
    rng = np.random.default_rng(seed)
    # An integer keeps enough spread to reach its neighbors.
    floor = np.zeros(size)
    for j, p in enumerate(params):
        if p.scale == "int":
            floor[j] = min(0.3 / (p.high - p.low), step)
    options = {
        "popsize": POPULATION, "bounds": [0.0, 1.0], "verbose": -9, "seed": np.nan,
        "randn": lambda *shape: rng.standard_normal(shape), "minstd": floor,
        "maxiter": evaluations // POPULATION, "tolfun": 0, "tolfunhist": 0, "tolflatfitness": 10 ** 6,
        "tolx": 1e-4, "tolstagnation": 10 ** 6,
    }

    def to_key(x):
        return tuple(p.from_unit(u) for p, u in zip(params, x))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        es = cma.CMAEvolutionStrategy(x0, step, options)
        while not es.stop():
            points = es.ask()
            es.tell(points, objective.rank([to_key(x) for x in points], POPULATION // 2))
            full = objective.full()
            history.append(min(full.values()) if full else float("inf"))
        return to_key(es.result.xfavorite)


def _design(objective: _Objective, count: int, seed: int) -> list[tuple]:
    """Quasi-random candidates (scrambled Sobol points) over the bounds of the constants."""
    params = list(objective.program.params.values())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                  # the number of points need not be a power of two
        points = qmc.Sobol(len(params), seed=seed).random(count)
    return [tuple(p.from_unit(u) for p, u in zip(params, x)) for x in points]


def tune(program: Program, env: BatchEnv, starts: list[dict], starts_count: int = 2, evaluations: int = 150,
         episodes: int = 200, racing: bool | None = None, seed: int = 0, limits: Limits | None = None,
         final_episodes: int = FINAL_EPISODES, design_share: float = DESIGN_SHARE, evaluate=None) -> TuneResult:
    """Tune the constants of a rule with at most ``starts_count * evaluations`` candidates.

    ``starts`` holds complete sets of constants: the proposed ones first, then the ones inherited from the
    parent. ``design_share=0`` begins the runs at these points only; a missing second start is then the middle
    of the bounds. A rule whose constants are all integers with at most as many combinations as evaluations is
    solved by enumeration.

    ``evaluate`` replaces ``evoim.evaluator.evaluate``, for an objective that is not the mean cost in one environment.
    It is called as ``evaluate(rule, constants, env, episodes, stream, first)`` or with ``limits`` by name, and returns an
    object with ``cost``, one value per episode, and ``mean``. ``env`` is passed on unchanged; the tuner itself reads
    only ``env.n``.
    """
    params = program.params
    racing = race_by_default(env, episodes) if racing is None else racing
    objective = _Objective(program, env, episodes, racing, limits, evaluate)
    starts = [program.clean_constants(s) for s in starts]
    if not params:
        cost = objective.simulate(program, {}, env, episodes, limits=limits).mean
        return TuneResult({}, cost, 1, episodes, 1, [({}, cost)], [cost])

    given = list(dict.fromkeys(objective.key(s) for s in starts))
    centers, history = [], []
    grid = _enumerate(program, evaluations * starts_count)
    if grid is not None:
        objective.rank(list(dict.fromkeys(given + grid)), FINALISTS)
    else:
        total = starts_count * evaluations
        design = max(0, int(round(design_share * total)) - len(given))
        points = given + _design(objective, design, seed) if design else given
        values = objective.rank(points, max(FINALISTS, starts_count, len(given)))
        if design:
            order = sorted(range(len(points)), key=values.__getitem__)
            begin = list(dict.fromkeys(points[j] for j in order))[:starts_count]
        else:
            begin = given[:starts_count]
        run = (total - len(points)) // starts_count
        for j in range(starts_count):
            if j < len(begin):
                start = np.array([p.to_unit(v) for p, v in zip(params.values(), begin[j])])
            else:
                start = np.full(len(params), 0.5)
            centers.append(_search(objective, start, run, 1000 * seed + j, STEP, history))

    full = objective.full()
    best = sorted(full, key=full.get)[:FINALISTS]
    finalists = list(dict.fromkeys(best + centers + given))
    if len(finalists) > 1 and final_episodes > 0:
        final = _Objective(program, env, final_episodes, racing, limits, evaluate)
        final._run = lambda key, first, count: objective._run(key, episodes + first, count)
        values = dict(zip(finalists, final.rank(finalists, 1)))
    else:
        values = {k: full.get(k, float("inf")) for k in finalists}
    order = sorted(finalists, key=values.get)
    named = [(dict(zip(objective.names, k)), values[k]) for k in order]
    return TuneResult(named[0][0], named[0][1], objective.proposed, objective.simulated, len(objective.costs),
                      named, history)
