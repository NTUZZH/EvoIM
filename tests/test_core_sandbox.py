"""Worker process: time limit, memory limit, blocked operations, recovery."""
import time

import pytest

from evoim.program import ProgramError, load_program
from evoim.sandbox import Limits, Worker, WorkerFailure
from evoim.evaluator import Budget, Problem, RuleEvaluator
from tests.toy_env import HEURISTIC, THRESHOLD

PROBLEM = Problem("toy", "tests.toy_env:ToyEnv", HEURISTIC, label="toy system")
FAST = Budget(evaluations=24, tune_episodes=50, score_episodes=200)
RULE = ('PARAMS = {}\ndef policy(assets, system, t, memory, c):\n    pf = assets["pf"]\n    %s\n'
        '    return np.where(pf > 0.5, REPAIR, NO_ACTION), pf\n')


@pytest.fixture(scope="module")
def worker():
    with Worker() as w:
        yield w


def test_results_and_errors(worker):
    value, pid = worker.run("tests.sandbox_tasks:echo", {"a": [1.5]})
    assert value == {"a": [1.5]} and pid == worker.pid
    with pytest.raises(WorkerFailure, match="an error of the evaluator itself"):
        worker.run("tests.sandbox_tasks:fail")
    assert worker.run("tests.sandbox_tasks:echo", 1)[1] == pid                # the process survives an error


@pytest.mark.parametrize("action", ["read", "process", "import", "evaluate", "remove"])
def test_guard_blocks_operations(worker, action):
    with pytest.raises(ProgramError, match="not allowed"):
        worker.run("tests.sandbox_tasks:forbidden", action)
    assert worker.run("tests.sandbox_tasks:read_after_guard")


def test_time_limit_counts_computing_time():
    """A call that only waits, for example because the machine is busy, is not stopped."""
    with Worker() as w:
        assert w.run("tests.sandbox_tasks:wait_or_work", 0.8, False) == "not stopped"
        with pytest.raises(ProgramError, match="time limit") as info:
            w.run("tests.sandbox_tasks:wait_or_work", 20, True)
        assert info.value.kind == "time"


def test_time_memory_and_recovery():
    limits = Limits(call_seconds=1.0, memory_mb=300)
    # a power tower keeps one call busy without a loop: 21 ** (2 ** 24)
    slow = RULE % 'y = (system["horizon"] + 1) ** (2 ** (system["horizon"] + 2 + 2))'
    large = RULE % 'y = np.ones((2 ** system["horizon"], 2 ** system["horizon"]))'
    # 16 more rows of 8 MB stay in the memory of the rule after every step
    hoard = RULE % ('memory["y"] = np.concatenate([memory.get("y", np.ones((1, 2 ** system["horizon"]))), '
                    'np.ones((system["n"] * system["n"], 2 ** system["horizon"]))])')
    assert all(load_program(text) for text in (slow, large, hoard))
    with RuleEvaluator(PROBLEM, FAST, limits=limits) as evaluator:
        assert evaluator(THRESHOLD).valid                                     # starts the process
        begin = time.monotonic()
        report = evaluator(slow)
        assert not report.valid and report.violation_kind in ("time", "memory") and report.score == 0
        assert time.monotonic() - begin < 20
        report = evaluator(large)
        assert not report.valid and report.violation_kind == "memory" and "memory" in report.violation
        assert evaluator(hoard).violation_kind == "memory"
        assert evaluator(THRESHOLD).stage == 3


def test_total_timeout():
    with Worker() as w:
        with pytest.raises(ProgramError, match="longer than"):
            w.run("time:sleep", 30, timeout=0.5)
        assert w.run("tests.sandbox_tasks:echo", 2)[0] == 2
