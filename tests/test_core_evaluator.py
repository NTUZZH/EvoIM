"""Simulation, output checks and the cascade."""
import numpy as np
import pytest

from evoim.evaluator import (Budget, Problem, Rule, RuleEvaluator, environment, evaluate, evaluate_structure,
                             standard_error)
from evoim.feedback import FeedbackGroups
from evoim.program import ProgramError
from tests.toy_env import HEURISTIC, THRESHOLD, ToyEnv

PROBLEM = Problem("toy", "tests.toy_env:ToyEnv", HEURISTIC, label="toy system", options={"cost_inspect": 3.0})
FAST = Budget(evaluations=36, tune_episodes=100, score_episodes=500)
RULE = ('PARAMS = {"x": (0.5, 0.01, 1.0, "linear")}\ndef policy(assets, system, t, memory, c):\n'
        '    pf = assets["pf"]\n%s\n')


def rule(*lines):
    return RULE % "\n".join("    " + line for line in lines)


def by_hand(env, constants, episodes, stream, first):
    """The threshold rule as plain numpy code."""
    env.reset(episodes, stream, first)
    total = np.zeros(episodes)
    while not env.done:
        assets, system = env.features()
        on = system["steps_left"] > constants["stop"]
        inspect = (assets["pf"] > constants["ins"]) & on
        action = np.where((assets["pf"] > constants["rep"]) & on, 2, np.where(inspect, 1, 0))
        total += sum(env.step(action, assets["pf"]).values())
    return total


def test_cost_equals_direct_simulation():
    env = ToyEnv()
    constants = {"ins": 0.1, "rep": 0.6, "stop": 3}
    for stream, first in (("search", 0), ("score", 17)):
        result = evaluate(THRESHOLD, constants, env, 300, stream, first)
        assert np.allclose(result.cost, by_hand(env, constants, 300, stream, first), rtol=0, atol=1e-10)
    assert sum(result.parts.values()) == pytest.approx(result.mean) and result.se == standard_error(result.cost)


def test_result_does_not_depend_on_the_batch(monkeypatch):
    env = ToyEnv(budget=30)
    whole = evaluate(THRESHOLD, None, env, 501, "score", 5, collect=True)
    monkeypatch.setattr("evoim.evaluator.BATCH_CELLS", 4 * 37)
    parts = evaluate(THRESHOLD, None, env, 501, "score", 5, collect=True)
    assert np.array_equal(whole.cost, parts.cost)
    for name, value in vars(whole.behavior).items():
        other = getattr(parts.behavior, name)
        if isinstance(value, np.ndarray):
            assert np.array_equal(value, other), name
        elif isinstance(value, dict):
            assert all(np.array_equal(value[k], other[k]) for k in value), name
    tail = evaluate(THRESHOLD, None, env, 100, "score", 406).cost
    assert np.array_equal(whole.cost[-100:], tail)


@pytest.mark.parametrize("lines, kind, part", [
    (["return pf", "return pf, pf"], "output", "two arrays"),
    (["return system_max(pf) > c['x'], pf"], "output", "action has shape (100, 1)"),
    (["return pf > c['x'], system_max(pf)"], "output", "priority has shape (100, 1)"),
    (["return pf > c['x'], np.log(pf - pf)"], "output", "priority contains values that are not finite"),
    (["return np.where(pf > 0, np.inf, 0), pf"], "output", "action contains values that are not finite"),
    (["return np.where(pf > c['x'], REPLACE, INSPECT), pf"], "output", "not available"),
    (["return np.where(pf > c['x'], MAJOR_REPAIR, INSPECT), pf"], "output", "not available"),
    (["return pf, pf"], "output", "not available"),
    (["return np.where(pf > c['x'] - 1, -1, 0), pf"], "output", "not available"),
    (["if pf > c['x']:", "    pf = 2 * pf", "return pf > c['x'], pf"], "runtime", "np.where"),
    (["pf[:, 0] = 0", "return pf > c['x'], pf"], "runtime", "read-only"),
    (["y = assets['rust']", "return pf > c['x'], pf"], "runtime", "assets has no entry 'rust'"),
    (["y = system['budget_remaining']", "return pf > c['x'], pf"], "runtime", "system has no entry"),
    (["y = assets['steps_left']", "return pf > c['x'], pf"], "runtime", "write system['steps_left']"),
    (["y = pf > c['x'] & pf > 0", "return pf > c['x'], pf"], "runtime", "parentheses"),
    (["y = memory['last']", "return pf > c['x'], pf"], "runtime", "memory.get('last', default)"),
    (["return top(pf, 1, pf) * REPAIR, pf"], "runtime", "mask must be a boolean"),
    (["return pf > np.ones((2, 2, 2, 2)) * c['x'], pf"], "runtime", "shape"),
    (["return pf > pf[0] * c['x'], pf"], "interface", "x[:, 0]"),
    (["return np.where(np.sort(pf, 0) > c['x'], REPAIR, INSPECT), pf"], "interface", "other rows"),
    (["return pf > pf.shape[0] / (pf.shape[0] + 2 + system['n']) * c['x'], pf"], "interface", "other rows"),
])
def test_faulty_program_gives_a_clean_failure(lines, kind, part):
    with pytest.raises(ProgramError) as info:
        evaluate_structure(PROBLEM, rule(*lines), budget=FAST)
    assert info.value.kind == kind and part in info.value.message, info.value.message
    assert len(info.value.message) < 450


def test_accepted_output_types():
    env = ToyEnv()
    a = evaluate(rule("return np.where(pf > c['x'], REPAIR, NO_ACTION), pf"), None, env, 50).cost
    b = evaluate(rule("action = np.zeros_like(pf)", "action[pf > c['x']] = REPAIR", "return action, pf"), None, env, 50)
    assert np.array_equal(a, b.cost)


def test_groups_of_components():
    """Pairs of components, as the two levels of a turbine, are handled with slices and np.repeat."""
    a = rule("pair = np.repeat(np.maximum(pf[:, ::2], pf[:, 1::2]), 2, axis=1)",
             "return np.where(pair > c['x'], REPAIR, INSPECT), pf")
    b = rule("other = np.stack([pf[:, 1], pf[:, 0], pf[:, 3], pf[:, 2]], axis=1)",
             "return np.where(np.maximum(pf, other) > c['x'], REPAIR, INSPECT), pf")
    assert np.array_equal(evaluate(a, None, ToyEnv(n=4), 200).cost, evaluate(b, None, ToyEnv(n=4), 200).cost)


def test_memory_keeps_values_and_not_views():
    """A stored feature keeps the value of its step, also when the environment reuses its buffers."""
    class Reusing(ToyEnv):
        def features(self):
            assets, system = super().features()
            if not hasattr(self, "buffer") or self.buffer.shape != assets["pf"].shape:
                self.buffer = np.empty(assets["pf"].shape)
            self.buffer[:] = assets["pf"]
            return {**assets, "pf": self.buffer}, system

    text = rule("before = memory.get('pf', pf)", "memory['pf'] = pf", "rise = pf - before",
                "return np.where(rise > c['x'], REPAIR, INSPECT), pf")
    assert np.array_equal(evaluate(text, None, ToyEnv(), 200).cost, evaluate(text, None, Reusing(), 200).cost)
    r = Rule(text)
    evaluate(r, None, ToyEnv(), 10)
    assert r.memory["pf"].flags.owndata


def test_cascade_report():
    report = evaluate_structure(PROBLEM, THRESHOLD, {"ins": 0.2, "other": 1.0}, FAST)
    env = environment(PROBLEM)
    again = evaluate(THRESHOLD, report.constants_after, env, 500, "score").cost
    expert = evaluate(HEURISTIC, None, env, 500, "score").cost
    assert report.valid and report.stage == 3 and report.stage3_cost == again.mean()
    assert report.score == pytest.approx(expert.mean() / again.mean())
    assert report.difference == pytest.approx((again - expert).mean())
    assert report.difference_se == pytest.approx(standard_error(again - expert))
    assert report.difference_se < np.hypot(standard_error(again), standard_error(expert))     # common random numbers
    assert report.stage3_cost < evaluate(THRESHOLD, None, env, 500, "score").mean
    assert evaluate_structure(PROBLEM, report.program_text, budget=FAST.__class__(starts=0, score_episodes=500)
                              ).stage3_cost == report.stage3_cost                              # the text is the rule
    assert report.complexity == 7 and "BREAKDOWN" in report.feedback_text
    assert report.to_dict()["constants_before"] == {"ins": 0.05, "rep": 0.5, "stop": 2}


def test_without_tuner_the_proposed_constants_are_used():
    budget = Budget(starts=0, score_episodes=300)
    report = evaluate_structure(PROBLEM, THRESHOLD, {"ins": 0.1, "rep": 0.4, "stop": 0}, budget)
    assert report.constants_after == {"ins": 0.05, "rep": 0.5, "stop": 2} and report.tuner_evaluations == 0


def test_poor_structure_is_not_tuned():
    poor = rule("return np.where(pf > c['x'] - 1, REPAIR, NO_ACTION), pf")                    # repairs always
    report = evaluate_structure(PROBLEM, poor, budget=FAST)
    assert report.valid and report.stage == 1 and report.tuner_evaluations == 0 and report.stage3_cost is None
    assert report.stage1_cost > 3 * 100 and "not tuned" in report.feedback_text and 0 < report.score < 1 / 3


def test_slow_rule_is_rejected():
    lines = ["y = np.ones((2 ** (system['n'] + 2 + 2 + 2), 2 ** (system['n'] + 2 + 2 + 2)))"]
    lines += [f"y{i} = np.exp(np.sort(y * system['n'] - y, axis=1))" for i in range(3)] + ["return pf > c['x'], pf"]
    with pytest.raises(ProgramError, match="times the computing time") as info:
        evaluate_structure(PROBLEM, rule(*lines), budget=FAST)
    assert info.value.kind == "time"


def test_worker_gives_the_same_report_as_a_direct_call():
    direct = evaluate_structure(PROBLEM, THRESHOLD, None, FAST, FeedbackGroups(tail=False), seed=3).to_dict()
    with RuleEvaluator(PROBLEM, FAST, FeedbackGroups(tail=False)) as evaluator:
        remote = evaluator(THRESHOLD, seed=3).to_dict()
        invalid = evaluator(THRESHOLD.replace("REPAIR", "REPLACE"))
        static = evaluator("import os")
    for key in ("seconds", "time_ratio"):
        direct.pop(key), remote.pop(key)
    assert direct == remote
    assert not invalid.valid and invalid.violation_kind == "output" and invalid.complexity == 7
    assert not static.valid and static.score == 0 and "imports are not allowed" in static.violation
