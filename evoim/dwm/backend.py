"""Evaluator backend for a rule search inside learned deterioration models.

The search loop uses this module instead of ``evoim/backend.py`` when the configuration of a run names it::

    backend: evoim.dwm.backend
    card_file: <problem card with the numbers of the learned model>
    feedback_groups: [breakdown, actions, constraints, heuristic, tail]
    evaluation: {ensemble: results/dwm/runs/<data set>.npz, kappa: 1.0, fitted_beliefs: true}

``evaluation`` holds the file of the ensemble (``evoim.dwm.hidden.Ensemble``, relative to the project folder), the
factor ``kappa``, the choice of the beliefs that a rule sees in the members (``evoim.envs.learned.member_envs``) and,
optionally, entries that replace those of the evaluation budget. ``scripts/dwm/prepare_runs.py``
writes the ensemble, the card and the configuration.

Differences from the search in the true simulator:

* a rule is tuned and scored with ``J_pess``, the mean cost over the members plus ``kappa`` standard deviations;
* the behavior report describes the member with the median cost of the rule, together with the expert heuristic in
  the same member, and a note states the mean and the standard deviation over the members;
* the expert heuristic has the constants that are best inside the learned models; the published constants were found
  in the true simulator;
* nothing from the true simulator enters: no published policy, no number of the original problem card.

The scores use the ``score`` stream of the learned environments, whose random numbers differ from those of the true
simulator. The true cost of a rule is computed after the search.
"""
from __future__ import annotations

import time
from dataclasses import asdict, fields
from functools import lru_cache
from pathlib import Path

import numpy as np

from evoim import backend as standard
from evoim import evaluator as ev
from evoim.checks import check_logic
from evoim.dwm.hidden import Ensemble
from evoim.envs.learned import EnsembleEnv, member_envs, pessimistic, spread_weights
from evoim.feedback import FeedbackGroups, build_report
from evoim.program import Program, load_program
from evoim.prompts import initial_programs
from evoim.prompts.initial import heuristic_program
from evoim.sandbox import Limits
from evoim.settings import get_setting
from evoim.tuner import tune

ROOT = Path(__file__).resolve().parents[2]


class LearnedProblem:
    """One data set: the environments of the members and the expert heuristic tuned in them."""

    def __init__(self, setting: str, path: str, kappa: float, fitted_beliefs: bool):
        file = Path(path)
        self.ensemble = Ensemble.load(file if file.is_absolute() else ROOT / file)
        if self.ensemble.setting != setting:
            raise ValueError(f"{path} was learned from histories of {self.ensemble.setting}, not of {setting}")
        self.setting, self.kappa = get_setting(setting), kappa
        self.members = member_envs(self.ensemble, fitted_beliefs)
        self.fitted_beliefs = fitted_beliefs
        self.env = EnsembleEnv(self.members, kappa)
        self.average = EnsembleEnv(self.members, 0.0)
        constants = self.ensemble.about.get("expert") or tune_expert(self.setting, self.average, kappa)
        self.heuristic = heuristic_program(self.setting.family, self.setting.n, self.setting.horizon, constants)
        ev.helpers.warm_up()
        ev.evaluate(self.heuristic, None, self.members[0], 2, collect=True)              # compile the kernels
        self._results: dict = {}

    def costs(self, rule, episodes: int, stream: str, first: int = 0) -> np.ndarray:
        """Costs ``(members, episodes)`` of a rule."""
        out, block = [], max(1, ev.BATCH_CELLS // self.env.n)
        for start in range(first, first + episodes, block):
            ev.evaluate(rule, None, self.average, min(block, first + episodes - start), stream, start)
            out.append(self.average.costs)
        return np.concatenate(out, axis=1)

    def heuristic_costs(self, episodes: int, stream: str) -> np.ndarray:
        return self._cached(("costs", episodes, stream), lambda: self.costs(ev.Rule(self.heuristic), episodes, stream))

    def heuristic_behavior(self, member: int, episodes: int, stream: str) -> ev.EvalResult:
        return self._cached((member, episodes, stream), lambda: ev.evaluate(
            self.heuristic, None, self.members[member], episodes, stream, collect=True))

    def _cached(self, key, make):
        if key not in self._results:
            self._results[key] = make()
        return self._results[key]


def tune_expert(setting, average: EnsembleEnv, kappa: float, episodes: int = 200) -> dict:
    """Interval and count of the expert heuristic with the lowest pessimistic score, by enumeration."""
    program = load_program(heuristic_program(setting.family, setting.n, setting.horizon, setting.expert_constants))
    rule, best = ev.Rule(program), None
    for interval in range(1, setting.horizon + 1):
        for count in range(1, setting.n + 1):
            rule.constants = {"interval": interval, "count": count}
            ev.evaluate(rule, None, average, episodes)
            value = pessimistic(average.costs.mean(1), kappa)[0]
            if best is None or value < best[0]:
                best = value, rule.constants
    return best[1]


@lru_cache(maxsize=4)
def learned_problem(setting: str, path: str, kappa: float, fitted_beliefs: bool) -> LearnedProblem:
    return LearnedProblem(setting, path, kappa, fitted_beliefs)


def _parts_of(spec: dict) -> tuple[LearnedProblem, dict]:
    options = dict(spec["options"])
    if "ensemble" not in options:
        raise ValueError("the option 'ensemble' with the file of the learned models is missing")
    problem = learned_problem(spec["setting"], str(options.pop("ensemble")), float(options.pop("kappa", 1.0)),
                              bool(options.pop("fitted_beliefs", False)))
    unknown = set(options) - {f.name for f in fields(ev.Budget)}
    if unknown:
        raise ValueError(f"unknown options {sorted(unknown)}")
    return problem, {**spec, "options": options}


def describe(spec: dict) -> dict:
    """Facts about the setting and the learned models for the prompts and the run header."""
    problem, plain = _parts_of(spec)
    setting, env = problem.setting, problem.members[0]
    env.reset(2, "search")
    assets, system = env.features()
    return {
        "family": setting.family, "n": env.n, "horizon": env.horizon, "discount": env.discount,
        "actions": [int(a) for a in env.actions],
        "asset_fields": sorted(assets),
        "system_fields": {k: "array" if np.ndim(system[k]) else "scalar" for k in sorted(system)},
        "has_budget": False, "rows_per_turbine": 2,
        "initial_programs": initial_programs(problem.heuristic, list(assets), env.actions),
        "budget": asdict(standard.budget(plain)), "learned_reference": None,
        "learned_model": {**problem.ensemble.about, "members": len(problem.members), "kappa": problem.kappa,
                          "fitted_beliefs": problem.fitted_beliefs},
    }


def _screen(rule, problem: LearnedProblem, episodes: int) -> np.ndarray:
    """Costs of the members on the first search episodes, with the test that episodes do not influence each other."""
    costs = problem.costs(rule, episodes, "search")
    for first, count in ev.inner_blocks(episodes):
        alone = ev.evaluate(rule, None, problem.members[0], count, first=first).cost
        if not np.allclose(alone, costs[0, first:first + count], rtol=1e-9, atol=0.0):
            raise ev.ProgramError("interface", "the decision for one system depends on other rows of the arrays; the "
                                               "first axis holds independent episodes, aggregate only over axis=1")
    return costs


def _episode_scores(costs: np.ndarray, kappa: float) -> np.ndarray:
    """One value per episode whose mean is the pessimistic score; differences of rules can be paired."""
    return costs.mean(0) + kappa * spread_weights(costs.mean(1)) @ costs


def evaluate_structure(problem: LearnedProblem, text: str, parent_constants: dict | None, budget: ev.Budget,
                       groups: FeedbackGroups, seed: int, limits: Limits | None) -> dict:
    """The cascade of ``evoim.evaluator.evaluate_structure`` with the pessimistic score."""
    clock = time.perf_counter
    begin, seconds = clock(), {}
    program: Program = load_program(text)
    kappa, episodes = problem.kappa, budget.stage1_episodes
    report = ev.RuleReport(valid=True, complexity=program.complexity, logic_lines=program.logic_lines,
                           notes=list(program.notes), constants_before=program.clean_constants())
    base = problem.heuristic_costs(episodes, "search")
    reference = problem.heuristic_behavior(0, episodes, "search")

    starts = [report.constants_before]
    inherited = program.clean_constants(parent_constants)
    if budget.starts > 0 and inherited not in starts:
        starts.append(inherited)
    first = [_screen(ev.Rule(program, c, limits), problem, episodes) for c in starts]
    values = [_episode_scores(c, kappa).mean() for c in first]
    best = int(np.argmin(values))
    report.stage1_cost, report.stage = float(values[best]), 1
    alone = ev.evaluate(program, starts[best], problem.members[0], episodes, limits=limits)
    report.time_ratio = ev._time_ratio(ev.Rule(program, starts[best], limits), problem.members[0], alone, reference)
    begin, seconds["stage1"] = clock(), clock() - begin

    constants, stream = starts[best], "score"
    rejected = report.stage1_cost > budget.stage1_ratio * _episode_scores(base, kappa).mean()
    if rejected:
        costs, stream = first[best], "search"
        note = (f"not tuned, because the cost with the proposed constants is above {budget.stage1_ratio:g} times the "
                f"cost of the expert heuristic ({episodes} episodes). ")
    else:
        if budget.starts > 0 and program.params:
            tuned = tune(program, problem.env, starts, starts_count=budget.starts, evaluations=budget.evaluations,
                         episodes=budget.tune_episodes, racing=False, seed=seed, limits=limits,
                         final_episodes=budget.score_episodes, design_share=budget.design_share)
            constants = tuned.constants
            report.tuner_evaluations = tuned.evaluations
            report.tuner_episodes = tuned.episodes * len(problem.members)
            report.stage = 2
            _screen(ev.Rule(program, constants, limits), problem, episodes)
        begin, seconds["stage2"] = clock(), clock() - begin
        episodes = budget.score_episodes
        costs = problem.costs(ev.Rule(program, constants, limits), episodes, "score")
        base = problem.heuristic_costs(episodes, "score")
        report.stage, note = 3, ""

    score, compare = _episode_scores(costs, kappa), _episode_scores(base, kappa)
    members = costs.mean(1)
    total, mean, sd = pessimistic(members, kappa)
    median = int(np.argsort(members, kind="stable")[(members.size - 1) // 2])
    result = ev.evaluate(program, constants, problem.members[median], episodes, stream, collect=True, limits=limits)
    baseline = problem.heuristic_behavior(median, episodes, stream)

    report.constants_after, report.program_text = constants, program.render(constants)
    report.heuristic_cost = float(compare.mean())
    report.difference = float((score - compare).mean())
    report.difference_se = ev.standard_error(score - compare)
    report.score = report.heuristic_cost / total if total > 0 else 0.0
    if not rejected:
        report.stage3_cost, report.stage3_se = total, ev.standard_error(score)
    report.cost_parts = result.parts
    report.inspection_intensity = result.behavior.per_component(1) / problem.env.horizon
    note += (f"the deterioration model was learned from records and is uncertain. The rule was run in {members.size} "
             f"learned models. Its cost is {mean:.4g} on average, with a standard deviation of {sd:.2g} between the "
             f"models; its score uses the average plus {kappa:g} times the standard deviation. All lines below describe "
             "the model with the median cost.")
    report.feedback_text = build_report(standard.label(problem.setting), result.behavior, baseline.behavior, None,
                                        groups, note)
    seconds["stage3"] = clock() - begin
    report.seconds = seconds
    return {**report.to_dict(), "member_costs": members.tolist(), "model_mean": mean, "model_sd": sd, "kappa": kappa}


def check(spec: dict, task: dict) -> dict:
    """Logic check of a rule in the learned models; its costs are means over the members."""
    problem, plain = _parts_of(spec)
    return check_logic(task["program"], None, problem.average, standard.budget(plain).score_episodes, limits=Limits())


def evaluate(spec: dict, task: dict) -> dict:
    """Runs the cascade in the learned models. A faulty program raises ``ProgramError``."""
    problem, plain = _parts_of(spec)
    groups = FeedbackGroups(**{name: name in spec["feedback_groups"] for name in FeedbackGroups.__dataclass_fields__})
    return evaluate_structure(problem, task["program"], task["parent_constants"], standard.budget(plain, task["initial"]),
                              groups, task["seed"], Limits())

