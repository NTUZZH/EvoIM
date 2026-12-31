"""CMA-ES tuner: small dimensions, integers, inherited constants, racing."""
import itertools

import numpy as np
import pytest

from evoim.evaluator import evaluate
from evoim.program import load_program
from evoim.tuner import _Objective, tune
from tests.toy_env import HEURISTIC, THRESHOLD, ToyEnv

ENV = {"cost_inspect": 3.0}
ONE = '''
PARAMS = {"ins": (0.9, 1e-3, 0.95, "log")}
def policy(assets, system, t, memory, c):
    inspect = np.where(assets["pf"] > c["ins"], INSPECT, NO_ACTION)
    return np.where(assets["last_outcome"] == 1, REPAIR, inspect), assets["pf"]
'''
TWO = ONE.replace('PARAMS = {', 'PARAMS = {"stop": (9, 0, 12, "int"), ').replace(
    'assets["pf"] > c["ins"]', '(assets["pf"] > c["ins"]) & (system["steps_left"] > c["stop"])')


def cost(text, constants, episodes=4000):
    return evaluate(text, constants, ToyEnv(**ENV), episodes, "score").cost


def test_one_constant():
    env = ToyEnv(**ENV)
    p = load_program(ONE)
    result = tune(p, env, [p.constants], evaluations=60, episodes=1000, final_episodes=4000)
    grid = [{"ins": v} for v in np.geomspace(0.01, 0.9, 40)]
    best = min(grid, key=lambda c: cost(ONE, c, 2000).mean())
    gap = cost(ONE, result.constants) - cost(ONE, best)
    assert gap.mean() < 0.01 * cost(ONE, best).mean() + 2 * gap.std() / np.sqrt(gap.size)
    assert set(result.constants) == {"ins"} and 100 <= result.evaluations <= 120
    assert result.history[-1] <= result.history[0]


def test_two_constants_with_an_integer():
    env = ToyEnv(**ENV)
    p = load_program(TWO)
    result = tune(p, env, [p.constants], evaluations=96, episodes=1000, final_episodes=4000)
    grid = [{"ins": v, "stop": s} for v, s in itertools.product(np.geomspace(0.02, 0.5, 12), range(0, 8))]
    best = min(grid, key=lambda c: cost(TWO, c, 1000).mean())
    gap = cost(TWO, result.constants) - cost(TWO, best)
    assert gap.mean() < 0.01 * cost(TWO, best).mean() + 2 * gap.std() / np.sqrt(gap.size)
    assert isinstance(result.constants["stop"], int)


def test_integer_grid_is_enumerated():
    env = ToyEnv(**ENV)
    p = load_program(HEURISTIC)
    result = tune(p, env, [p.constants], racing=False, episodes=100)
    costs = {(i, m): evaluate(p, {"interval": i, "m": m}, env, 100).mean for i in range(1, 20) for m in range(1, 5)}
    best = sorted(costs, key=costs.get)[:4]
    assert result.distinct == 76 and all((c["interval"], c["m"]) in best + [(3, 4)] for c, _ in result.finalists)


def test_rule_without_constants():
    p = load_program("PARAMS = {}\ndef policy(assets, system, t, memory, c):\n"
                     "    return np.where(assets['last_outcome'] == 1, REPAIR, INSPECT), assets['pf']")
    result = tune(p, ToyEnv(), [{}])
    assert result.constants == {} and result.evaluations == 1


def test_repeatable_and_independent_of_the_global_generator():
    p = load_program(THRESHOLD)
    np.random.seed(1)
    state = np.random.get_state()[1].copy()
    a = tune(p, ToyEnv(**ENV), [p.constants, {"ins": 0.2, "rep": 0.9, "stop": 0}], evaluations=48, seed=5)
    assert np.array_equal(state, np.random.get_state()[1])
    np.random.seed(2)
    b = tune(p, ToyEnv(**ENV), [p.constants, {"ins": 0.2, "rep": 0.9, "stop": 0}], evaluations=48, seed=5)
    assert (a.constants, a.cost, a.episodes) == (b.constants, b.cost, b.episodes)


def test_good_starts_are_used_and_poor_ones_replaced(monkeypatch):
    """The CMA-ES runs begin at the best of the given constants and the quasi-random points."""
    from evoim import tuner
    begun = []
    original = tuner._search
    monkeypatch.setattr(tuner, "_search", lambda o, start, *rest: begun.append(start) or original(o, start, *rest))
    p = load_program(THRESHOLD)
    env = ToyEnv(**ENV)
    good = tune(p, env, [p.constants], evaluations=300, seed=1).constants
    poor = {"ins": 0.9, "rep": 0.01, "stop": 10}
    unit = {k: np.array([q.to_unit(c[n]) for n, q in p.params.items()]) for k, c in (("good", good), ("poor", poor))}
    begun.clear()
    tune(p, env, [poor, good], evaluations=60, seed=2)
    assert len(begun) == 2 and np.allclose(begun[0], unit["good"])
    assert not any(np.allclose(b, unit["poor"]) for b in begun)
    begun.clear()
    tune(p, env, [poor, good], evaluations=60, seed=2, design_share=0)
    assert np.allclose(begun[0], unit["poor"]) and np.allclose(begun[1], unit["good"])


def test_racing_default():
    from evoim.tuner import race_by_default
    assert not race_by_default(ToyEnv(n=5), 200) and race_by_default(ToyEnv(n=50), 200)


def test_start_is_never_lost():
    """A good starting point stays among the finalists even when the search budget is tiny."""
    p = load_program(THRESHOLD)
    good = tune(p, ToyEnv(**ENV), [p.constants], evaluations=96).constants
    result = tune(p, ToyEnv(**ENV), [good], starts_count=1, evaluations=12, seed=9)
    assert good in [c for c, _ in result.finalists]


def test_constants_that_fail_are_avoided():
    text = THRESHOLD.replace("    return action, pf", "    return np.where(c['ins'] > 0.5, np.inf, action), pf")
    p = load_program(text.replace("0.5, np.inf", "c['rep'], np.inf"))
    result = tune(p, ToyEnv(**ENV), [p.constants], evaluations=48)
    assert np.isfinite(result.cost) and result.constants["ins"] <= result.constants["rep"]


def test_racing_keeps_the_elite_and_saves_episodes():
    """The elite of a generation gets exact costs, and the ranking inside it equals the full comparison."""
    p = load_program(THRESHOLD)
    rng = np.random.default_rng(0)
    env = ToyEnv(**ENV)
    agree = saved = 0
    for _ in range(30):
        keys = [tuple(q.from_unit(u) for q, u in zip(p.params.values(), rng.random(3))) for _ in range(12)]
        full, race = _Objective(p, env, 400, False, None), _Objective(p, env, 400, True, None)
        a, b = np.array(full.rank(keys, 6)), np.array(race.rank(keys, 6))
        agree += len(set(np.argsort(a)[:6]) & set(np.argsort(b)[:6]))
        saved += 1 - race.simulated / full.simulated
        assert np.argmin(a) == np.argmin(b) and a.min() == b.min()
    assert agree >= 0.97 * 180 and saved / 30 > 0.15


def test_another_objective():
    """``evaluate`` replaces the simulation in every stage of the tuner."""
    from types import SimpleNamespace
    calls = []

    def distance(rule, constants, env, episodes, stream="search", first=0, limits=None):
        calls.append((env, stream, first))
        value = (rule.constants["ins"] - 0.2) ** 2 + (rule.constants["rep"] - 0.6) ** 2 + 0.01 * rule.constants["stop"]
        cost = np.full(episodes, value)
        return SimpleNamespace(cost=cost, mean=float(cost.mean()))

    p, place = load_program(THRESHOLD), SimpleNamespace(n=3)
    result = tune(p, place, [p.constants], evaluations=240, episodes=10, seed=1, final_episodes=20, evaluate=distance)
    assert result.constants["ins"] == pytest.approx(0.2, abs=0.05) and result.constants["rep"] == pytest.approx(0.6, abs=0.05)
    assert result.constants["stop"] == 0 and all(env is place and stream == "search" for env, stream, _ in calls)
    assert {first for *_, first in calls} == {0, 10}
    assert tune(load_program(NO_CONSTANTS), place, [{}], episodes=4, evaluate=lambda *a, **k: SimpleNamespace(mean=7.0)).cost == 7.0


NO_CONSTANTS = "PARAMS = {}\ndef policy(assets, system, t, memory, c):\n    return 0 * assets['pf'], assets['pf']"
