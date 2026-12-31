"""Search for one rule on a population of systems: backend for ``evoim.loop`` (SearchConfig.backend).

A structure passes the cascade of ``evoim.evaluator``, with the population in place of one setting: a short run with the
proposed constants, tuning of the constants on all training systems together, and the final cost with the report. The
cost is the mean over the systems of (cost / norm of the system), the objective of ``evoim.population.tuning``.
All stages use the search stream; the final cost uses the episodes of the last comparison of the tuner.

``spec["options"]``: ``systems`` (file), ``norms`` (name -> norm), ``references`` (name -> [rule text, constants], the
rule behind the norm), ``fields`` ("cost", "raw" or "belief", the last one without prices), ``initial`` (list of [name, program]), ``time_reference`` (program)
and the entries of ``BUDGET``.
"""
from __future__ import annotations

import time
from functools import lru_cache

import numpy as np

from evoim import helpers, prompts
from evoim.evaluator import Rule, _screen, evaluate as simulate, standard_error
from evoim.feedback import _num, _signed
from evoim.population.envs import LOOKAHEADS, read_systems
from evoim.population.tuning import Population, tune_population
from evoim.program import ProgramError, load_program
from evoim.sandbox import Limits

RAW_ASSETS = ("pf", "pf_next", "p_detect", "cond_mean", "last_outcome", "steps_since_inspection", "steps_since_repair",
              "importance", "level", "cost_inspect", "cost_repair", "cost_failure")
COST_ASSETS = ("risk_next",) + tuple(f"{q}_{h}" for q in ("risk_wait", "repair_gain", "inspection_value")
                                     for h in LOOKAHEADS) + ("shared_risk",)
PRICES = ("cost_inspect", "cost_repair", "cost_failure", "campaign_price")
ASSETS = {"raw": RAW_ASSETS, "cost": RAW_ASSETS + COST_ASSETS, "belief": tuple(x for x in RAW_ASSETS if x not in PRICES)}
SYSTEM = ("n", "tolerated", "units", "pf_sys", "horizon", "steps_left", "discount", "campaign_cost", "campaign_price")

_AHEAD = {"3": "3 steps", "6": "6 steps", "12": "12 steps", "all": "all remaining steps"}
prompts.FAMILY_FIELDS["population"] = {
    "pf": "probability that the component has failed, given all actions and inspection outcomes so far",
    "importance": "derivative of the failure probability of the unit with respect to pf of the component",
    "level": "wind farm: structural level, 0 or 1; k-out-of-n system: 0",
    "cost_failure": "failure price F of the system, the same for all components",
    "risk_next": "F [importance x (pf_next - pf)], money",
    **{f"risk_wait_{k}": f"risk_wait(h) for h = {v}, money" for k, v in _AHEAD.items()},
    **{f"repair_gain_{k}": f"repair_gain(h) for h = {v}, money" for k, v in _AHEAD.items()},
    **{f"inspection_value_{k}": f"inspection_value(h) for h = {v}, money" for k, v in _AHEAD.items()},
    "shared_risk": "shared_risk, money, one value per unit repeated for its components",
    "n": "number of components of the system",
    "tolerated": "k-out-of-n system: number n - k of failed components with which it still works; wind farm: 0",
    "units": "number of units: 1 for a k-out-of-n system, number of turbines for a wind farm",
    "pf_sys": "failure probability of the unit, mean over the units",
    "campaign_price": "campaign price of the system, 0 when it has none",
}

BUDGET = {"stage1_episodes": 100, "stage1_limit": 10.0, "starts": 2, "evaluations": 450, "tune_episodes": 200,
          "score_episodes": 2000}
TIME_FACTOR = 20.0


# ------------------------------------------------------------------------------------------ the fields a rule sees
class View:
    """The listed fields of a table, with further fields that are constant.

    A rule receives only listed fields (``Rule.__call__`` asks with ``in``). The recorder of the behavior reads the prices by name,
    also when they are not listed.
    """

    def __init__(self, source, names, more=None):
        self.source, self.more = source, more or {}
        self.names = [x for x in names if x in self.more or x in source]

    def __contains__(self, name):
        return name in self.names

    def __getitem__(self, name):
        return self.more[name] if name in self.more else self.source[name]

    def __iter__(self):
        return iter(self.names)

    def __len__(self):
        return len(self.names)

    def keys(self):
        return list(self.names)


def make_env(system, fields: str = "cost"):
    """Simulator of a system whose features have the same names in both families."""
    env = system.make_env()
    inner = env.features
    farm = system.family == "owf"
    facts = {"tolerated": 0 if farm else system.n - system.k, "units": system.n // 2 if farm else 1}
    cache = {}

    def features():
        assets, table = inner()
        if cache.get("source") is not assets:
            more = {}
            if not farm:
                if cache.get("shape") != (env.episodes, env.n):
                    cache["level"], cache["shape"] = np.zeros((env.episodes, env.n), dtype=np.int64), (env.episodes, env.n)
                more["level"] = cache["level"]
            cache["source"], cache["views"] = assets, (View(assets, ASSETS[fields], more), View(
                table, SYSTEM if fields != "belief" else [x for x in SYSTEM if x not in PRICES], facts))
        return cache["views"]

    env.features = features
    return env


# ------------------------------------------------------------------------------------------ the training population
class Training:
    def __init__(self, options: dict):
        rows = {s.name: s for s in read_systems(options["systems"])}
        self.names = list(options["norms"])
        self.systems = [rows[name] for name in self.names]
        self.envs = [make_env(s, options["fields"]) for s in self.systems]
        self.norms = np.array([options["norms"][name] for name in self.names], dtype=float)
        self.population = Population(self.envs, self.norms)
        self.budget = {**BUDGET, **{k: v for k, v in options.items() if k in BUDGET}}
        self.options = options
        helpers.warm_up()
        for env in self.envs:
            simulate(options["time_reference"], None, env, 2, collect=True)
        self.reference_seconds = self.seconds(options["time_reference"], None)
        self._reference = None

    def seconds(self, rule, constants):
        return sum(simulate(rule, constants, env, self.budget["stage1_episodes"]).seconds for env in self.envs)

    @property
    def score_block(self):
        """First search episode and number of episodes of the final cost, equal to the last comparison of the tuner."""
        return self.budget["tune_episodes"], self.budget["score_episodes"]

    def observe(self, program, constants):
        """Results with behavior statistics on every system."""
        first, episodes = self.score_block
        return [simulate(program, constants, env, episodes, "search", first, collect=True, limits=Limits()) for env in self.envs]

    def reference(self):
        """Behavior of the rule that was tuned for each system alone; it may read all fields."""
        if self._reference is None:
            first, episodes = self.score_block
            self._reference = [simulate(*self.options["references"][s.name], make_env(s), episodes, "search", first, collect=True)
                               for s in self.systems]
        return self._reference


@lru_cache(maxsize=4)
def _training(key: str) -> Training:
    import json
    return Training(json.loads(key))


def training(options: dict) -> Training:
    import json
    return _training(json.dumps(options, sort_keys=False))


# ------------------------------------------------------------------------------------------ entry points of the loop
def describe(spec: dict) -> dict:
    t = training(spec["options"])
    env = t.envs[0]
    env.reset(2, "search")
    assets, system = env.features()
    return {"family": "population", "n": "3 to 100", "horizon": None, "discount": env.discount,
            "actions": [int(a) for a in env.actions], "asset_fields": sorted(assets),
            "system_fields": {k: "array" if np.ndim(system[k]) else "scalar" for k in sorted(system)},
            "has_budget": False, "initial_programs": [tuple(x) for x in spec["options"]["initial"]], "budget": t.budget}


def evaluate(spec: dict, task: dict) -> dict:
    """The cascade for one program. A faulty program raises ``ProgramError``."""
    clock = time.perf_counter
    t, limits = training(spec["options"]), Limits()
    b, begin = t.budget, clock()
    program = load_program(task["program"])
    out = {"complexity": program.complexity, "logic_lines": program.logic_lines, "seconds": {}}

    starts = [program.clean_constants()]
    inherited = program.clean_constants(task["parent_constants"])
    if inherited not in starts:
        starts.append(inherited)
    results = [[_screen(Rule(program, c, limits), env, b["stage1_episodes"]) for env in t.envs] for c in starts]
    first = [float(np.mean([r.mean / norm for r, norm in zip(rs, t.norms)])) for rs in results]
    out["stage1_cost"] = min(first)
    seconds = sum(r.seconds for r in results[0])
    for _ in range(2):
        if seconds > TIME_FACTOR * t.reference_seconds:
            seconds = min(seconds, t.seconds(program, starts[0]))
    if seconds > TIME_FACTOR * t.reference_seconds:
        raise ProgramError("time", f"the rule needs {seconds / t.reference_seconds:.0f} times the computing time of a threshold "
                                   f"rule; the limit is {TIME_FACTOR:.0f}")
    out["time_ratio"] = seconds / t.reference_seconds
    begin, out["seconds"]["stage1"] = clock(), clock() - begin
    constants, rejected = starts[first.index(min(first))], False
    if not task["initial"] and out["stage1_cost"] > b["stage1_limit"]:
        rejected = True
    elif program.params:
        tuned = tune_population(program, t.population, starts, starts_count=b["starts"], evaluations=b["evaluations"],
                                episodes=b["tune_episodes"], seed=task["seed"], limits=limits,
                                final_episodes=b["score_episodes"])
        constants = tuned.constants
        out.update(tuner_evaluations=tuned.evaluations, tuner_episodes=tuned.episodes)
        for env in t.envs:
            _screen(Rule(program, constants, limits), env, b["stage1_episodes"])
    begin, out["seconds"]["stage2"] = clock(), clock() - begin

    found = t.observe(program, constants)
    cost = np.mean([r.cost / norm for r, norm in zip(found, t.norms)], axis=0)
    parts = {k: float(np.mean([r.parts.get(k, 0.0) / norm for r, norm in zip(found, t.norms)]))
             for k in ("inspection", "repair", "risk", "campaign")}
    out.update(valid=True, constants_after=constants, program_text=program.render(constants), cost_parts=parts,
               score=1.0 / float(cost.mean()), system_costs={s: r.mean for s, r in zip(t.names, found)},
               inspection_intensity=float(np.mean([r.behavior.per_component(1) / env.horizon
                                                   for r, env in zip(found, t.envs)])))
    if not rejected:
        out.update(stage3_cost=float(cost.mean()), stage3_se=standard_error(cost))
    note = (f"not tuned, because the normalized cost with the proposed constants, {out['stage1_cost']:.3g}, is above "
            f"{b['stage1_limit']:g}") if rejected else ""
    out["feedback_text"] = report(t, found, cost, parts, set(spec["feedback_groups"]), note)
    out["seconds"]["stage3"] = clock() - begin
    return out


# ------------------------------------------------------------------------------------------ report
_FAMILY = {"struct_uc": "k-out-of-n", "owf": "wind farm"}
_SIZE = {"small": "3 to 10 components", "medium": "11 to 40", "large": "41 to 100"}


def _values(parts: dict) -> str:
    return " | ".join(f"{k} {v:.3f}" for k, v in parts.items())


def report(t: Training, found, cost, parts, groups: set, note: str = "") -> str:
    """Report on one rule in normalized cost, by family and size, in the order of the report of a single setting."""
    own = t.reference() if "heuristic" in groups else None
    lines = [f"TRAINING SYSTEMS: {len(t.envs)} systems of both families"]
    if note:
        lines.append(f"NOTE: {note}")
    lines.append(f"NORMALIZED COST, mean over the systems (lower is better): {cost.mean():.4g} (standard error "
                 f"{standard_error(cost):.2g}); 1 is the cost of a fixed rule tuned for each system alone")
    if "breakdown" in groups:
        lines.append(f"BREAKDOWN of the normalized cost: {_values(parts)}")
    ratios = [r.mean / norm for r, norm in zip(found, t.norms)]
    keys = [(s.family, s.stratum) for s in t.systems]
    lines.append("BY FAMILY AND SIZE (inspections, repairs: per component and episode; costs: normalized):")
    for key in dict.fromkeys(keys):
        rows = [i for i, x in enumerate(keys) if x == key]
        text = [f"cost {np.mean([ratios[i] for i in rows]):.3f}"]
        if "breakdown" in groups:
            text.append(_values({k: np.mean([found[i].parts.get(k, 0.0) / t.norms[i] for i in rows]) for k in parts}))
        if "actions" in groups:
            text.append(" | ".join(f"{name} {_num(np.mean([found[i].behavior.per_component(c) for i in rows]))}"
                                   for c, name in ((1, "inspections"), (2, "repairs"))))
        lines.append(f"  {_FAMILY[key[0]]}, {_SIZE[key[1]]}: " + "; ".join(text))
        if own and groups & {"breakdown", "actions"}:
            text = []
            if "breakdown" in groups:
                text.append(" | ".join(f"{k} {np.mean([(found[i].parts.get(k, 0) - own[i].parts.get(k, 0)) / t.norms[i] for i in rows]):+.3f}"
                                       for k in parts))
            if "actions" in groups:
                text.append(" | ".join(f"{name} {_signed(np.mean([found[i].behavior.per_component(c) - own[i].behavior.per_component(c) for i in rows]))}"
                                       for c, name in ((1, "inspections"), (2, "repairs"))))
            lines.append("    difference to the fixed rules tuned for each system alone: " + "; ".join(text))
    if "actions" in groups:
        thirds = np.mean([r.behavior.counts.mean(axis=0) / r.behavior.n for r in found], axis=0)
        lines.append("ACTIONS per component by third of the horizon (inspect/repair), mean over the systems: "
                     + " | ".join("/".join(f"{x:.2f}" for x in row) for row in thirds))
        late = [r.behavior.active_steps.mean() / r.behavior.horizon for r in found]
        lines.append(f"STEPS with at least one action: {100 * np.mean([x for x, s in zip(late, t.systems) if s.campaign]):.0f}% in systems "
                     f"with a campaign price, {100 * np.mean([x for x, s in zip(late, t.systems) if not s.campaign]):.0f}% in the others")
    if "tail" in groups:
        lines.append("SYSTEMS with the highest normalized cost:")
        for i in sorted(range(len(ratios)), key=lambda i: -ratios[i])[:2]:
            s, env = t.systems[i], t.envs[i]
            shape = f"n = {s.n}, tolerated = {s.n - s.k}" if s.family == "struct_uc" else f"n = {s.n}"
            price = "/".join(f"{x:.3g}" for x in np.atleast_1d(env.inspect if s.family == "owf" else env.cost_inspect))
            line = (f"  {_FAMILY[s.family]}, {shape}, inspection price {price}, failure price {env.failure_price:.4g}, campaign price "
                    f"{env.campaign_price:.3g}: normalized cost {ratios[i]:.3f}")
            if "breakdown" in groups:
                line += "; " + _values({k: found[i].parts.get(k, 0.0) / t.norms[i] for k in parts})
            lines.append(line)
    return "\n".join(lines)
