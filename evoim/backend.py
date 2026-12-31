"""Connects the search loop with the settings registry and the evaluator.

The loop calls the functions of this module inside a worker process. ``describe`` returns what the prompts and the
run header need to know about a setting; ``evaluate`` runs the evaluation cascade on one program; ``check`` runs the
logic check of ``evoim.checks`` on the rule that a finished run reports. Another module with the first two functions,
and optionally the third, can be named in the configuration of a run, for example for tests or for a
search in a learned model.

``spec`` holds ``setting``, ``tuner``, ``feedback_groups`` and ``options``. The options replace entries of the
evaluation budget (``evoim.evaluator.Budget``), for example ``{"starts": 1, "evaluations": 100}``.
"""
from __future__ import annotations

import csv
import re
from dataclasses import asdict
from functools import lru_cache

import numpy as np

from evoim.checks import check_logic
from evoim.evaluator import Budget, Problem, environment, evaluate_structure
from evoim.feedback import FeedbackGroups, LearnedReference
from evoim.prompts import initial_programs
from evoim.sandbox import Limits
from evoim.settings import REFERENCE, Setting, get_setting

# Tuner effort per structure, equal to the profiles ``small`` and ``large`` of ``configs/search.yaml``.
TUNER_SMALL = {"starts": 2, "evaluations": 450}           # evaluations per start
TUNER_LARGE = {"starts": 1, "evaluations": 300}

_RUN = re.compile(r"/test/test_10000_(?P<method>[a-z]+)_.*?_(?P<family>owf_sarl|owf|structsarl_uc|structsarl_c|"
                  r"struct_uc|struct_c)_(?P<n>\d+)(?P<campaign>_cc_True)?_(?P<seed>\d+)__")


# -------------------------------------------------------------------- published learned policies
@lru_cache(maxsize=1)
def _best_runs() -> dict:
    """The published run with the lowest cost for every IMP-MARL setting: method, seed, cost, action shares."""
    csv.field_size_limit(10 ** 7)
    best: dict = {}
    for path in sorted(REFERENCE.glob("impmarl_runs_*.csv")):
        with path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                m = _RUN.search(row["path"])
                if m is None:
                    continue
                name = f"{m['family'].replace('sarl', '').rstrip('_')}_{m['n']}{'_cc' if m['campaign'] else ''}"
                cost = float(row["cost_best"])
                if name not in best or cost < best[name]["cost"]:
                    best[name] = {"cost": cost, "method": m["method"], "seed": int(m["seed"]), "row": row}
    return best


def learned_reference(setting: Setting) -> LearnedReference | None:
    """Cost and action shares of the best checkpoint of the best published run of a setting.

    The shares are the published test statistics per component and step. One method (DQN) logs joint actions of
    all components; a joint action is a number with one base-3 digit per component, so its share of inspections
    is the share of digits equal to 1.
    """
    run = _best_runs().get(setting.reference_name)
    if run is None:
        cost = setting.reference.get("marl_best_seed")
        return LearnedReference(cost=cost) if cost else None
    row = run["row"]
    share = {int(k[12:-5]): float(v) for k, v in row.items() if re.fullmatch(r"test_action_\d+_mean", k) and v}
    digits = 1 if len(share) <= 3 else round(np.log(max(share) + 1) / np.log(3))
    if max(share) >= 3 ** digits:
        raise ValueError(f"unexpected action numbers in {row['path']}")
    totals = [0.0, 0.0, 0.0]
    for number, p in share.items():
        for _ in range(digits):
            totals[number % 3] += p / digits
            number //= 3
    return LearnedReference(cost=run["cost"], inspection_share=totals[1], repair_share=totals[2],
                            source=f"{run['method']}, seed {run['seed']}")


# -------------------------------------------------------------------- setting and budget
def label(setting: Setting) -> str:
    """Short name of a setting for the feedback report."""
    if setting.family.startswith("struct"):
        text = f"{setting.k}-out-of-{setting.n} system" + (", correlated damage" if setting.correlated else "")
    elif setting.family == "owf":
        text = f"wind farm, {setting.units} turbine{'' if setting.units == 1 else 's'}"
    else:
        return setting.name
    return text + (", campaign cost" if setting.campaign_cost else "")


@lru_cache(maxsize=None)
def problem(name: str) -> Problem:
    setting = get_setting(name)
    return Problem(name=name, factory=setting.factory, heuristic=setting.heuristic, options=dict(setting.options),
                   label=label(setting), learned=learned_reference(setting))


def budget(spec: dict, initial: bool = False) -> Budget:
    """Budget of the size class with the changes of the run.

    An initial program passes the first stage at any cost, because the archive needs its score.
    """
    setting = get_setting(spec["setting"])
    episodes = setting.episodes
    small = setting.size_class == "small"
    values = {"stage1_episodes": episodes.screen, "tune_episodes": episodes.tune, "score_episodes": episodes.score,
              **(TUNER_SMALL if small else TUNER_LARGE), **spec["options"]}
    if not spec["tuner"]:
        values["starts"] = 0
    if initial:
        values["stage1_ratio"] = float("inf")
    return Budget(**values)


# -------------------------------------------------------------------- entry points of the loop
def describe(spec: dict) -> dict:
    """Facts about the setting for the prompts and the run header."""
    setting, env = get_setting(spec["setting"]), environment(problem(spec["setting"]))
    env.reset(2, "search")
    assets, system = env.features()
    learned = problem(spec["setting"]).learned
    network = getattr(env, "network", None)                  # roads: the budget fields exist without a limit, too
    return {
        "family": setting.family, "n": env.n, "horizon": env.horizon, "discount": env.discount,
        "actions": [int(a) for a in env.actions],
        "asset_fields": sorted(assets),
        "system_fields": {k: "array" if np.ndim(system[k]) else "scalar" for k in sorted(system)},
        "has_budget": "budget_remaining" in system and getattr(network, "constrained", True),
        "rows_per_turbine": 2,
        "initial_programs": initial_programs(setting.heuristic, list(assets), env.actions),
        "budget": {k: v for k, v in asdict(budget(spec)).items()},
        "learned_reference": asdict(learned) if learned else None,
    }


def evaluate(spec: dict, task: dict) -> dict:
    """Runs the cascade. A faulty program raises ``ProgramError``."""
    groups = FeedbackGroups(**{name: name in spec["feedback_groups"]
                               for name in FeedbackGroups.__dataclass_fields__})
    report = evaluate_structure(problem(spec["setting"]), task["program"], task["parent_constants"],
                                budget(spec, task["initial"]), groups, task["seed"], Limits())
    return report.to_dict()


def check(spec: dict, task: dict) -> dict:
    """Logic check of a rule with its constants on the first score episodes; ``task`` holds ``program``."""
    return check_logic(task["program"], None, environment(problem(spec["setting"])), budget(spec).score_episodes,
                       limits=Limits())
