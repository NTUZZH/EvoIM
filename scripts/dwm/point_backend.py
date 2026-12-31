"""Evaluator backend for a rule search in one estimated deterioration model.

The search loop uses this module instead of ``evoim/backend.py``. Cascade, tuner, budget and feedback report are those of
``evoim.evaluator.evaluate_structure``; only the environment is replaced by that of the model fitted to all records of one
data set (``evoim.envs.learned.point_env``, arm ``single`` of ``scripts/dwm/fixed_rules_study.py``). The expert
heuristic has the interval and count that are best in the estimated model. Nothing of the true model enters.

``evaluation`` of the search configuration holds ``ensemble`` (file written by ``scripts/dwm/prepare_model_search.py``) next to
the usual entries of the budget.
"""
from __future__ import annotations

from dataclasses import asdict
from functools import lru_cache

import numpy as np

from evoim import backend as standard
from evoim.checks import check_logic
from evoim.dwm.hidden import Ensemble
from evoim.envs.learned import point_env
from evoim.evaluator import Problem, environment, evaluate_structure
from evoim.feedback import FeedbackGroups
from evoim.prompts import initial_programs
from evoim.prompts.initial import heuristic_program
from evoim.sandbox import Limits
from evoim.settings import get_setting


def make(path: str):
    return point_env(Ensemble.load(path))


@lru_cache(maxsize=2)
def problem(name: str, path: str) -> Problem:
    model, s = Ensemble.load(path), get_setting(name)
    if model.setting != name:
        raise ValueError(f"{path} was estimated from records of {model.setting}, not of {name}")
    return Problem(name=name, factory=f"{__name__}:make", options={"path": path}, label=standard.label(s), learned=None,
                   heuristic=heuristic_program(s.family, s.n, s.horizon, model.about["expert"]))


def _parts(spec: dict) -> tuple[Problem, dict]:
    options = dict(spec["options"])
    return problem(spec["setting"], options.pop("ensemble")), {**spec, "options": options}


def describe(spec: dict) -> dict:
    p, plain = _parts(spec)
    env = environment(p)
    env.reset(2, "search")
    assets, system = env.features()
    return {
        "family": get_setting(spec["setting"]).family, "n": env.n, "horizon": env.horizon, "discount": env.discount,
        "actions": [int(a) for a in env.actions], "asset_fields": sorted(assets),
        "system_fields": {k: "array" if np.ndim(system[k]) else "scalar" for k in sorted(system)},
        "has_budget": False, "rows_per_turbine": 2,
        "initial_programs": initial_programs(p.heuristic, list(assets), env.actions),
        "budget": asdict(standard.budget(plain)), "learned_reference": None,
        "estimated_model": Ensemble.load(p.options["path"]).about,
    }


def evaluate(spec: dict, task: dict) -> dict:
    p, plain = _parts(spec)
    groups = FeedbackGroups(**{name: name in spec["feedback_groups"] for name in FeedbackGroups.__dataclass_fields__})
    return evaluate_structure(p, task["program"], task["parent_constants"], standard.budget(plain, task["initial"]), groups,
                              task["seed"], Limits()).to_dict()


def check(spec: dict, task: dict) -> dict:
    p, plain = _parts(spec)
    return check_logic(task["program"], None, environment(p), standard.budget(plain).score_episodes, limits=Limits())
