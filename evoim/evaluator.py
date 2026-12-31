"""Evaluation of policy programs: simulation, evaluation cascade and the report on one structure.

``evaluate`` simulates a rule with given constants. ``evaluate_structure`` runs the cascade on program text:

* stage 1: a few untuned episodes; rejects faulty programs and structures far above the expert heuristic;
* stage 2: tuning of the constants (``evoim/tuner.py``);
* stage 3: the score on the ``score`` stream, with the behavior statistics and the feedback report.

``RuleEvaluator`` runs the cascade in a worker process and is the entry point for untrusted programs.
"""

from __future__ import annotations

import importlib
import math
import time
import traceback
from dataclasses import asdict, dataclass, field

import numpy as np

from evoim import helpers
from evoim.envs.base import BatchEnv
from evoim.feedback import Behavior, FeedbackGroups, LearnedReference, Recorder, build_report
from evoim.program import SOURCE_NAME, Program, ProgramError, load_program
from evoim.sandbox import Guard, Limits, Worker

TIME_FACTOR = 20.0               # computing time of a rule relative to the expert heuristic
TIME_FLOOR = 1e-4                # seconds per step that every rule may use
BATCH_CELLS = 20_000             # episodes x components simulated together
ALONE_EPISODES = 6               # episodes repeated alone to test that episodes do not influence each other
ALONE_POSITIONS = (0.2, 0.44, 0.75)     # positions of the repeated blocks in the batch


# ------------------------------------------------------------------------------------------ one rule
def _explain(err: Exception, program: Program, available: dict) -> ProgramError:
    """Translate an exception raised inside a rule into a message for the author of the rule."""
    line = None
    for frame in traceback.extract_tb(err.__traceback__):
        if frame.filename == SOURCE_NAME:
            line = frame.lineno
    text = str(err).strip().splitlines()[0][:200] if str(err).strip() else type(err).__name__
    if isinstance(err, MemoryError):
        return ProgramError("memory", "the rule needs too much memory")
    if isinstance(err, KeyError):
        key = err.args[0] if err.args else ""
        for name, fields in (("assets", program.asset_fields), ("system", program.system_fields)):
            if key in fields and key not in available[name]:
                other = "system" if name == "assets" else "assets"
                if key in available[other]:
                    return ProgramError("runtime", f"{name} has no entry '{key}'; write {other}['{key}']")
                return ProgramError("runtime", f"{name} has no entry '{key}' in this setting; available: "
                                               f"{', '.join(sorted(map(str, available[name])))}")
        text = f"memory has no entry '{key}' yet; use memory.get('{key}', default)"
    elif "truth value of an array" in text:
        text = ("an array was used as a single true/false value; 'if', 'and', 'or', 'not', min(), max() and "
                "a < x < b work on numbers only; use np.where, &, |, ~, np.minimum, np.maximum")
    elif "'bitwise_and' not supported" in text or "'bitwise_or' not supported" in text:
        text = "& and | bind stronger than comparisons; put every comparison in parentheses: (a > b) & (c > d)"
    elif "read-only" in text:
        text = "the input arrays are read-only; copy first, for example x = assets['pf'].copy()"
    elif "could not be broadcast" in text or "could not broadcast" in text:
        text += "; assets have shape (episodes, components), sums over components (episodes, 1)"
    elif not isinstance(err, helpers.HelperError):
        text = f"{type(err).__name__}: {text}"
    source = ""
    if line is not None:
        first = program._tree.body[0].lineno
        rows = program.source.split("\n")
        if 0 <= line - first < len(rows):
            source = f" in `{rows[line - first].strip()[:100]}`"
    return ProgramError("runtime", f"runtime error{source}: {text}")


def _arrays(out):
    """The two results of a rule as arrays, or None. The conversion of nested lists can fail or grow, so it runs
    under the same limits as the rule."""
    if not isinstance(out, tuple) or len(out) != 2:
        return None
    try:
        return tuple(np.asarray(x) for x in out)
    except ValueError:
        raise ProgramError("output", "action and priority must be arrays of the shape (episodes, components), not "
                                     "nested lists of different lengths") from None


def _view(value):
    if isinstance(value, np.ndarray):
        value = value.view()
        value.flags.writeable = False
    return value


class Rule:
    """A program with constants, ready to act. Keeps the memory of the running episodes."""

    def __init__(self, program: Program | str, constants: dict | None = None, limits: Limits | None = None):
        self.program = load_program(program) if isinstance(program, str) else program
        self.constants = self.program.clean_constants(constants)
        self._policy = self.program.build()
        self._limits = limits
        self.start()

    def start(self):
        """Forget the past; called at the start of the episodes."""
        self.memory: dict = {}
        self.seconds = 0.0
        self._guard = Guard(self._limits) if self._limits else None

    def __call__(self, assets, system, t):
        """Return ``(action, priority)`` as arrays, or None when the rule returned something else."""
        p = self.program
        fields = {k: _view(assets[k]) for k in p.asset_fields if k in assets}
        scalars = {k: _view(system[k]) for k in p.system_fields if k in system}
        constants = dict(self.constants)
        clock = time.thread_time
        try:
            with np.errstate(all="ignore"):
                begin = clock()
                if self._guard is None:
                    out = _arrays(self._policy(fields, scalars, t, self.memory, constants))
                else:
                    with self._guard:
                        out = _arrays(self._policy(fields, scalars, t, self.memory, constants))
                self.seconds += clock() - begin
        except ProgramError:
            raise
        except Exception as err:
            raise _explain(err, p, {"assets": assets, "system": system}) from None
        for key, value in self.memory.items():          # never keep a view of a buffer of the environment
            if isinstance(value, np.ndarray) and not (value.flags.owndata and value.flags.writeable):
                self.memory[key] = value.copy()
        return out


def check_output(out, env: BatchEnv):
    """Action codes ``(E, n)`` and priorities ``(E, n)`` of one step, or a ``ProgramError``."""
    shape = (env.episodes, env.n)
    if out is None:
        raise ProgramError("output", "policy must return two arrays: action, priority")
    action, priority = out
    for name, x in (("action", action), ("priority", priority)):
        if x.dtype.kind not in "biuf":
            raise ProgramError("output", f"{name} must be a numeric array")
        if x.shape != shape:
            raise ProgramError("output", f"{name} has shape {x.shape}, expected (episodes, components) = {shape}")
        if x.dtype.kind == "f" and not np.isfinite(x).all():
            raise ProgramError("output", f"{name} contains values that are not finite (nan or inf)")
    try:
        return env.check_action(action), priority
    except ValueError as err:
        raise ProgramError("output", str(err)) from None


# ------------------------------------------------------------------------------------------ simulation
@dataclass
class EvalResult:
    """Costs of one rule on a block of episodes."""

    cost: np.ndarray                     # (E,)
    parts: dict                          # name -> mean cost
    seconds: float                       # computing time inside the rule
    behavior: Behavior | None = None

    @property
    def mean(self) -> float:
        return float(self.cost.mean())

    @property
    def se(self) -> float:
        return standard_error(self.cost)


def standard_error(x) -> float:
    x = np.asarray(x)
    return float(x.std(ddof=1) / math.sqrt(x.size)) if x.size > 1 else float("nan")


def _simulate(rule: Rule, env: BatchEnv, episodes: int, stream: str, first: int, collect: bool):
    env.reset(episodes, stream, first)
    rule.start()
    recorder = Recorder(env) if collect else None
    totals: dict = {}
    while not env.done:
        t = env.t
        assets, system = env.features()
        out = rule(assets, system, t)
        action, priority = check_output(out, env)
        if recorder is not None:
            recorder.before(assets, system)
        for name, value in env.step(action, priority).items():
            totals[name] = totals[name] + value if name in totals else np.array(value, dtype=float)
        if recorder is not None:
            recorder.after(action, t)
    cost = sum(totals.values())
    if not np.isfinite(cost).all():
        raise ProgramError("output", "the cost of an episode is not finite")
    return cost, totals, recorder.result(cost, totals) if recorder is not None else None


def evaluate(program: Program | str | Rule, constants: dict | None, env: BatchEnv, episodes: int,
             stream: str = "search", first: int = 0, collect: bool = False,
             limits: Limits | None = None) -> EvalResult:
    """Simulate episodes ``first`` to ``first + episodes - 1`` of a stream.

    The episodes run in blocks of about ``BATCH_CELLS / n``; the result does not depend on the block size.
    ``collect`` adds the behavior statistics.
    """
    rule = program if isinstance(program, Rule) else Rule(program, constants, limits)
    block = max(1, BATCH_CELLS // env.n)
    costs, parts, behaviors, seconds = [], [], [], 0.0
    for start in range(first, first + episodes, block):
        size = min(block, first + episodes - start)
        cost, totals, behavior = _simulate(rule, env, size, stream, start, collect)
        costs.append(cost)
        parts.append(totals)
        behaviors.append(behavior)
        seconds += rule.seconds
    names = list(dict.fromkeys(name for p in parts for name in p))
    return EvalResult(
        cost=np.concatenate(costs),
        parts={name: float(np.concatenate([p[name] for p in parts]).mean()) for name in names},
        seconds=seconds,
        behavior=Behavior.join(behaviors) if collect else None)


# ------------------------------------------------------------------------------------------ settings
@dataclass(frozen=True)
class Problem:
    """What the evaluator needs to know about one setting."""

    name: str
    factory: str                         # "module:function" that returns the environment
    heuristic: str                       # expert heuristic as program text with its published constants
    options: dict = field(default_factory=dict)
    label: str = ""
    learned: LearnedReference | None = None

    def make_env(self) -> BatchEnv:
        module, function = self.factory.split(":")
        return getattr(importlib.import_module(module), function)(**self.options)

    @property
    def key(self) -> tuple:
        return self.name, self.factory, self.heuristic, repr(sorted(self.options.items()))


@dataclass(frozen=True)
class Budget:
    """Episodes and evaluations of the cascade."""

    stage1_episodes: int = 100
    stage1_ratio: float = 3.0
    starts: int = 2                      # 0 switches the tuner off
    evaluations: int = 150               # per start
    tune_episodes: int = 200
    score_episodes: int = 2000
    racing: bool | None = None           # None: decided from the size of the setting
    design_share: float = 1 / 3          # share of the quasi-random design in the tuner's evaluations

    @classmethod
    def small(cls, correlated=False, **changes) -> "Budget":
        return cls(**{"tune_episodes": 1000 if correlated else 200, **changes})

    @classmethod
    def large(cls, correlated=False, **changes) -> "Budget":
        return cls(**{"starts": 1, "evaluations": 60, "tune_episodes": 500 if correlated else 200,
                      "score_episodes": 1000, **changes})


@dataclass
class RuleReport:
    """Outcome of the cascade for one structure, with plain values only."""

    valid: bool
    score: float = 0.0                           # cost of the heuristic / cost of the rule; 0 when invalid
    violation: str = ""
    violation_kind: str = ""
    stage: int = 0                               # last stage completed
    program_text: str = ""                       # rule with its tuned constants
    constants_before: dict = field(default_factory=dict)
    constants_after: dict = field(default_factory=dict)
    complexity: int | None = None
    logic_lines: int | None = None
    notes: list = field(default_factory=list)
    stage1_cost: float | None = None
    stage3_cost: float | None = None
    stage3_se: float | None = None
    heuristic_cost: float | None = None
    difference: float | None = None              # rule minus heuristic, paired by episode
    difference_se: float | None = None
    inspection_intensity: float | None = None    # inspections per component and step
    tuner_evaluations: int = 0
    tuner_episodes: int = 0
    feedback_text: str = ""
    cost_parts: dict = field(default_factory=dict)
    time_ratio: float | None = None              # computing time relative to the expert heuristic
    seconds: dict = field(default_factory=dict)  # wall time per stage

    def to_dict(self) -> dict:
        return asdict(self)


# ------------------------------------------------------------------------------------------ cascade
_ENVIRONMENTS: dict = {}
_HEURISTICS: dict = {}


def environment(problem: Problem) -> BatchEnv:
    """Environment of a setting, built once per process."""
    if problem.key not in _ENVIRONMENTS:
        _ENVIRONMENTS[problem.key] = problem.make_env()
        helpers.warm_up()
        evaluate(problem.heuristic, None, _ENVIRONMENTS[problem.key], 2, collect=True)    # compile kernels
    return _ENVIRONMENTS[problem.key]


def heuristic_result(problem: Problem, episodes: int, stream: str, collect: bool) -> EvalResult:
    """Expert heuristic on the first episodes of a stream, simulated once per process."""
    key = problem.key, episodes, stream, collect
    if key not in _HEURISTICS:
        _HEURISTICS[key] = evaluate(problem.heuristic, None, environment(problem), episodes, stream,
                                    collect=collect)
    return _HEURISTICS[key]


def inner_blocks(episodes: int) -> list[tuple[int, int]]:
    """First episode and size of small blocks inside a batch, for a second simulation of each block alone.

    The numbers of episodes before and after a block are odd and differ. The first row, the last row, the number
    of rows, the row numbers counted from both ends and the mirrored rows therefore all change. Several blocks are
    needed because a rule that reads one other row often finds the same values there.
    """
    count = max(1, min(ALONE_EPISODES, episodes - 4))
    count += (episodes - count) % 2
    rest = episodes - count
    return sorted({(int(share * rest) // 2 * 2 + (rest > 0), count) for share in ALONE_POSITIONS})


def _screen(rule: Rule, env: BatchEnv, episodes: int) -> EvalResult:
    """Cost on the first search episodes, and the check that the episodes of a batch are independent.

    Small blocks from inside the batch are simulated again on their own. Their costs change when the rule reads
    other rows, for example the last one, or the number of rows.
    """
    result = evaluate(rule, None, env, episodes)
    for first, count in inner_blocks(episodes):
        alone = evaluate(rule, None, env, count, first=first)
        if not np.allclose(alone.cost, result.cost[first:first + count], rtol=1e-9, atol=0.0):
            raise ProgramError("interface", "the decision for one system depends on other rows of the arrays; the "
                                            "first axis holds independent episodes, aggregate only over axis=1")
    return result


def _time_ratio(rule: Rule, env: BatchEnv, result: EvalResult, reference: EvalResult) -> float:
    """Computing time relative to the expert heuristic; a rule above the limit is measured again twice.

    ``TIME_FLOOR`` seconds per step are always allowed, so a trivial heuristic does not set a tiny limit.
    """
    base = max(reference.seconds, TIME_FLOOR * env.horizon / TIME_FACTOR)
    seconds = result.seconds
    for _ in range(2):
        if seconds > TIME_FACTOR * base:
            seconds = min(seconds, evaluate(rule, None, env, result.cost.size).seconds)
    ratio = seconds / base
    if ratio > TIME_FACTOR:
        raise ProgramError("time", f"the rule needs {ratio:.0f} times the computing time of the expert heuristic; "
                                   f"the limit is {TIME_FACTOR:.0f}")
    return ratio


def evaluate_structure(problem: Problem, text: str, parent_constants: dict | None = None,
                       budget: Budget = Budget(), groups: FeedbackGroups = FeedbackGroups(), seed: int = 0,
                       limits: Limits | None = None) -> RuleReport:
    """Run the cascade on program text. Raises ``ProgramError`` when the program breaks a rule."""
    from evoim.tuner import tune

    clock = time.perf_counter
    begin = clock()
    program = load_program(text)
    env = environment(problem)
    report = RuleReport(valid=True, complexity=program.complexity, logic_lines=program.logic_lines,
                        notes=list(program.notes), constants_before=program.clean_constants())
    reference = heuristic_result(problem, budget.stage1_episodes, "search", True)
    begin, report.seconds["setup"] = clock(), clock() - begin

    # Stage 1: the proposed constants, and the constants of the parent where the names match. Without the tuner
    # only the proposed constants count.
    starts = [report.constants_before]
    inherited = program.clean_constants(parent_constants)
    if budget.starts > 0 and inherited not in starts:
        starts.append(inherited)
    results = [_screen(Rule(program, c, limits), env, budget.stage1_episodes) for c in starts]
    best = min(range(len(starts)), key=lambda j: results[j].mean)
    report.stage1_cost, report.stage = results[best].mean, 1
    report.time_ratio = _time_ratio(Rule(program, starts[best], limits), env, results[best], reference)
    begin, report.seconds["stage1"] = clock(), clock() - begin

    constants = starts[best]
    rejected = report.stage1_cost > budget.stage1_ratio * reference.mean
    if rejected:
        result = evaluate(program, constants, env, budget.stage1_episodes, collect=True, limits=limits)
        baseline = reference
        note = (f"not tuned, because the cost with the proposed constants is above {budget.stage1_ratio:g} times the "
                f"cost of the expert heuristic ({budget.stage1_episodes} episodes)")
    else:
        # Stage 2: tuning on the search stream.
        if budget.starts > 0 and program.params:
            tuned = tune(program, env, starts, starts_count=budget.starts, evaluations=budget.evaluations,
                         episodes=budget.tune_episodes, racing=budget.racing, seed=seed, limits=limits,
                         final_episodes=budget.score_episodes, design_share=budget.design_share)
            constants = tuned.constants
            report.tuner_evaluations, report.tuner_episodes = tuned.evaluations, tuned.episodes
            report.stage = 2
            _screen(Rule(program, constants, limits), env, budget.stage1_episodes)
        begin, report.seconds["stage2"] = clock(), clock() - begin
        # Stage 3: score and behavior.
        result = evaluate(program, constants, env, budget.score_episodes, "score", collect=True, limits=limits)
        baseline = heuristic_result(problem, budget.score_episodes, "score", True)
        report.stage, note = 3, ""

    difference = result.cost - baseline.cost
    report.constants_after = constants
    report.program_text = program.render(constants)
    report.heuristic_cost = baseline.mean
    report.difference, report.difference_se = float(difference.mean()), standard_error(difference)
    report.score = baseline.mean / result.mean if result.mean > 0 else 0.0
    if not rejected:
        report.stage3_cost, report.stage3_se = result.mean, result.se
    report.cost_parts = result.parts
    report.inspection_intensity = (result.behavior.per_component(1) / env.horizon
                                   if 1 in result.behavior.codes else 0.0)
    report.feedback_text = build_report(problem.label or problem.name, result.behavior, baseline.behavior,
                                        problem.learned, groups, note)
    report.seconds["stage3"] = clock() - begin
    return report


class RuleEvaluator:
    """Runs the cascade in a worker process. One evaluator serves one caller at a time."""

    def __init__(self, problem: Problem, budget: Budget = Budget(), groups: FeedbackGroups = FeedbackGroups(),
                 limits: Limits = Limits(), timeout: float | None = 1800.0):
        self.problem, self.budget, self.groups = problem, budget, groups
        self.limits, self.timeout = limits, timeout
        self._worker = Worker()

    def __call__(self, text: str, parent_constants: dict | None = None, seed: int = 0) -> RuleReport:
        """Report on program text. A faulty program gives ``valid=False``, score 0 and the violation."""
        try:
            program = load_program(text)
        except ProgramError as err:
            return RuleReport(valid=False, violation=err.message, violation_kind=err.kind,
                              program_text=text if isinstance(text, str) else "")
        try:
            return self._worker.run("evoim.evaluator:evaluate_structure", self.problem, text, parent_constants,
                                    self.budget, self.groups, seed, self.limits, timeout=self.timeout)
        except ProgramError as err:
            return RuleReport(valid=False, violation=err.message, violation_kind=err.kind,
                              program_text=program.render(), constants_before=program.clean_constants(),
                              complexity=program.complexity, logic_lines=program.logic_lines,
                              notes=list(program.notes))

    def close(self):
        self._worker.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
