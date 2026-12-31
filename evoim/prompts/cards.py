"""Problem cards: one factual description per benchmark family.

A card states the system, the course of a step, the deterioration, the actions, the costs and the objective. The
costs are those that the simulator charges, with every property of their calculation, for example the failure
probability that enters the risk cost of a wind turbine after an inspection. A card contains no advice on rules and
no published result. The cards of the sewer pipes and of the large portfolio are written next to their settings. Every number is copied from the official code of the
benchmark or computed from its models; ``tests/test_loop_cards.py`` compares the cards with that code.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

STRUCT_K = {3: 2, 5: 4, 10: 9, 50: 48, 100: 95}

# Failure belief of a component at steps 0, 5, 10, ... when no action is ever taken.
PF_STRUCT_UC = ((0, 0.0), (5, 3.5e-4), (10, 4.0e-3), (15, 1.3e-2), (20, 2.7e-2), (25, 4.4e-2), (30, 6.3e-2))
PF_STRUCT_C = ((0, 0.0), (5, 2.4e-4), (10, 3.6e-3), (15, 1.2e-2), (20, 2.6e-2), (25, 4.3e-2), (30, 6.3e-2))
PF_OWF = (((0, 0.0), (5, 3.2e-3), (10, 3.4e-2), (15, 9.0e-2), (20, 1.6e-1)),
          ((0, 0.0), (5, 6.8e-4), (10, 9.3e-3), (15, 2.9e-2), (20, 5.8e-2)),
          ((0, 0.0), (5, 1.3e-4), (10, 2.7e-3), (15, 1.1e-2), (20, 2.4e-2)))


@dataclass(frozen=True)
class RoadNetwork:
    description: str
    segments: int
    start: tuple                       # initial distribution over the condition classes
    travel_factor: float               # cost per unit of additional travel time
    budgets: dict                      # variant -> budget per renewal period


ROADS = {
    "ToyExample-v2": RoadNetwork(
        "a small road network with 6 junctions and 12 road segments of 1 mile each",
        12, (0.85, 0.05, 0.05, 0.05, 0.0), 49819.43,
        {"": 6.5e6, "critical-budget": 4.5e6, "moderate-budget": 1.0e7}),
    "Cologne-v1": RoadNetwork(
        "a motorway network with 60 road segments of 1.2 to 26.4 km, 503 km in total",
        60, (0.6, 0.134, 0.133, 0.133, 0.0), 236.36,
        {"": 2.0e8, "critical-budget": 1.5e8, "moderate-budget": 3.0e8}),
    "CologneBonnDusseldorf-v1": RoadNetwork(
        "a motorway network with 178 road segments of 0.5 to 41.2 km, 1,839 km in total",
        178, (0.6, 0.134, 0.133, 0.133, 0.0), 243.97,
        {"": 8.0e8, "critical-budget": 5.0e8, "moderate-budget": 1.0e9}),
}
ROAD_VARIANTS = ("", "critical-budget", "moderate-budget", "only-maintenance", "unconstrained")


def _course(pairs) -> str:
    return ", ".join(f"{pf:.2g} at t = {t}" for t, pf in pairs)


STRUCT = """System: {n} components of the same type. The system works while at least {k} of its {n} components work, and it
fails when {fails} or more components have failed. pf_sys is the current probability that the system has failed.
Time: 30 steps, t = 0 to 29. Costs of step t are multiplied by {discount}^t.
Deterioration: fatigue damage of a component grows over time and is hidden. pf is the current probability that a
component has failed, given all actions and inspection outcomes so far. The speed of the damage growth depends
on the number of steps since the last repair. When no action is ever taken, pf of a component is
{course}.{common}
Course of a step: the requested actions are executed, the damage of the components without a repair grows by one
step, then the outcomes of the inspections arrive and update pf. The rule sees them at the next step.
Actions per component and step: no action, inspect, repair.
Inspection: cost {inspect}. The outcome is detection or no detection. The probability of a detection grows with the
damage, from below 0.001 for small damage to 0.93 for a failed component.
Repair: cost 20. The component returns to the damage distribution of a new component.
Campaign cost: {campaign}
Risk cost: 10000 times the increase of pf_sys in the step. When repairs lower pf_sys in the step, it is 10000 times
the new value of pf_sys. The outcomes of the inspections of the step are not yet used in this calculation. The change
of pf_sys by an inspection outcome is not charged in any step.
Objective: lowest expected total discounted cost."""

STRUCT_COMMON = """
Common factor: the initial damage of all components depends on one unknown common factor. An inspection outcome of
one component therefore changes pf of all components that have not been repaired yet. After a repair the damage
of a component no longer depends on the common factor."""

OWF = """System: an offshore wind farm with {turbines} turbine{plural}. The support structure of a turbine has three
levels. Levels 0 and 1 can be inspected and repaired, level 2 cannot be acted on. A turbine fails when any of its
three levels fails. {layout}
Time: 20 steps, t = 0 to 19. Costs of step t are multiplied by {discount}^t.
Deterioration: fatigue damage of every level grows over time and is hidden. pf is the current probability that a
level has failed, given all actions and inspection outcomes so far. The speed of the damage growth depends on
the number of steps since the last repair. When no action is ever taken, pf is
  level 0: {course0};
  level 1: {course1};
  level 2: {course2}.
Course of a step: the requested actions are executed, the damage of the levels without a repair grows by one step,
then the outcomes of the inspections arrive and update pf. The rule sees them at the next step.
Actions per component and step: no action, inspect, repair.
Inspection: cost {inspect0} at level 0 and {inspect1} at level 1. The outcome is detection or no detection. The
probability of a detection grows with the damage, from 0.13 (level 0) or 0.06 (level 1) without damage to 0.97 for
a failed level.
Repair: cost 10 at level 0 and 30 at level 1. The level returns to the damage distribution of a new structure.
Campaign cost: {campaign}
Risk cost: 1000 times the increase of the failure probability of each turbine in the step, summed over the
turbines. When the new value for a turbine is lower than the value at the start of the step, it is 1000 times the new
value. The outcomes of the inspections of the step are not yet used in this calculation. The change of the failure
probability by an inspection outcome is not charged in any step.
{accounting}
Objective: lowest expected total discounted cost."""

# Failure probability of a turbine that enters the risk cost, by the option ``accounting`` of the simulator.
OWF_ACCOUNTING = {
    "official": """Failure probability of a turbine in the risk cost: the value at the start of the step is calculated from pf of each
level. The new value is calculated from the new pf of each level when no level of the turbine is inspected in the
step. When level 0 is inspected and level 1 is not, the new pf of level 0 is used for all three levels. When level 1
is inspected, the new pf of level 1 is used for all three levels, whether level 0 is inspected or not.""",
    "per_level": """Failure probability of a turbine in the risk cost: the value at the start of the step is calculated from pf of each
level, and the new value from the new pf of each level. An inspection does not change this calculation.""",
}

ROAD = """System: {description}. A component is one segment.
Time: {horizon} steps, t = 0 to {last}. {discounting}
Condition: every segment is in one of five condition classes, 0 (as new) to 4 (worst). The class is hidden. At the
start the classes 0 to 4 have the probabilities {start}.
Deterioration: in every step without a repair or replacement a segment moves to the next class with a probability
that grows with the number of steps since its last replacement (or since the start): 0.03 in all classes at first,
0.06 to 0.11 after 10 steps, 0.08 to 0.19 after 20 steps and 0.11 to 0.27 after 30 steps; the lower value holds for
class 0, the higher one for class 3.
Observation: every step gives an observed class for every segment. It is right with probability 0.8 in the classes
0 and 4 and 0.6 in the classes 1 to 3; otherwise it is a neighboring class. With an inspection it is right with
probability 0.95 in class 0, 0.9 in the classes 1 to 3 and 1.0 in class 4. After a replacement the observed class is 0.
p_state0 to p_state4 use all observations except the one at t = 0.
Actions per segment and step, with the cost per mile of segment length:
- no action: 3,000.
- inspect: 10,000. It only improves the observation of this step.
- minor repair: 2,003,000. Class 1 moves to 0 with probability 0.85. A higher class improves by one class with
  probability 0.40 and by two classes with probability 0.45. With probability 0.03 a class below 4 gets worse by one
  class. Otherwise the class stays.
- major repair: 7,503,000. The segment moves to class 0 with probability 0.95, 0.80, 0.70 and 0.45 from the classes
  1, 2, 3 and 4, and otherwise to class 1 or 2.
- replace: 35,000,000, or 42,000,000 from class 4. The segment moves to class 0, and its deterioration starts again
  at the lowest speed. Repairs do not change the speed.
Forced replacement: a segment that is observed in class 4 in two consecutive steps is replaced whatever the rule
requests, at 42,000,000 per mile.
{budget}
{traffic}
Terminal cost: at the end every segment costs, per mile, 0, 2,000,000, 2,000,000, 7,500,000 or 42,000,000 in the
classes 0 to 4, weighted with the final belief.
Objective: lowest expected total cost."""

ROAD_BUDGET = """Budget: {budget:,.0f} for every period of 5 steps; an unused amount expires. All costs of actions are charged to
it, except forced replacements. The cost of no action for all segments and the rest of the period is set aside
first. The dispatcher funds the requests in the order of priority, highest first, until the first request that
the remaining budget cannot pay; this request and all later ones become no action. In this check a replacement counts
with 42,000,000 per mile; the amount charged is 35,000,000 per mile when the segment is not in class 4."""
ROAD_NO_BUDGET = "Budget: none. All requests are executed."
ROAD_TRAFFIC = """Traffic: works lower the capacity of a segment during the step, to 75% (minor repair), 75% (major repair) or 50%
(replacement). The free travel time rises by 6% for a major repair and by 25% for a replacement. Drivers choose
new routes. The additional travel time of the whole network is weighted with the duration of the longest work
of the step, 0.08 (minor repair), 0.29 (major repair) or 1.0 (replacement) of a step, and costs {factor:,.2f} per unit
of time."""
ROAD_NO_TRAFFIC = "Traffic: not part of the costs."


def split_road_name(name: str) -> tuple[str, str]:
    """Network and variant of a road setting, for example ("Cologne-v1", "critical-budget")."""
    for network in sorted(ROADS, key=len, reverse=True):
        if name == network:
            return network, ""
        if name.startswith(network + "-") and name[len(network) + 1:] in ROAD_VARIANTS:
            return network, name[len(network) + 1:]
    raise KeyError(f"no problem card for the setting {name!r}")


def problem_card(name: str, discount: float | None = None, horizon: int | None = None,
                 rows_per_turbine: int = 2) -> str:
    """Card of a setting. ``name`` follows ``evoim/settings.py``.

    The cards of bridges depend on the learned model and stand in ``configs/cards``; a run names the file.
    """
    if name.startswith("sewer_"):
        from evoim.envs import sewer_settings
        return sewer_settings.problem_card(name)
    if name.startswith("LargeSys-"):
        from evoim.envs import infralib_settings
        return infralib_settings.problem_card(name)
    match = re.fullmatch(r"struct_(uc|c)_(\d+)(_cc)?", name)
    if match:
        kind, n, campaign = match[1], int(match[2]), bool(match[3])
        k = STRUCT_K[n]
        return STRUCT.format(
            n=n, k=k, fails=n - k + 1, discount=0.95 if discount is None else discount,
            course=_course(PF_STRUCT_UC if kind == "uc" else PF_STRUCT_C),
            common=STRUCT_COMMON if kind == "c" else "", inspect="0.2" if campaign else "1",
            campaign="5 in every step with at least one inspection or repair. It is paid once per step for the whole\n"
                     "system." if campaign else "none.")
    match = re.fullmatch(r"owf_(\d+)(_cc)?(_per_level)?", name)
    if match:
        turbines, campaign = int(match[1]), bool(match[2])
        levels = ", ".join(f"level {i}" for i in range(rows_per_turbine))
        return OWF.format(
            turbines=turbines, plural="" if turbines == 1 else "s",
            layout=f"The components are ordered turbine by turbine: {levels} of the first turbine, and so on.",
            discount=0.95 if discount is None else discount,
            course0=_course(PF_OWF[0]), course1=_course(PF_OWF[1]), course2=_course(PF_OWF[2]),
            inspect0="0.2" if campaign else "1", inspect1="1" if campaign else "4",
            campaign="5 in every step with at least one inspection or at least one repair at level 1. It is paid once\n"
                     "per step for the whole wind farm." if campaign else "none.",
            accounting=OWF_ACCOUNTING["per_level" if match[3] else "official"])
    network, variant = split_road_name(name)
    road = ROADS[network]
    horizon = horizon or 50
    budget = road.budgets.get(variant, road.budgets[""])
    return ROAD.format(
        description=road.description, horizon=horizon, last=horizon - 1,
        discounting="Costs are not discounted." if discount in (None, 1, 1.0)
        else f"Costs of step t are multiplied by {discount}^t.",
        start=", ".join(f"{p:g}" for p in road.start),
        budget=ROAD_NO_BUDGET if variant == "unconstrained" else ROAD_BUDGET.format(budget=budget),
        traffic=ROAD_NO_TRAFFIC if variant == "only-maintenance" else ROAD_TRAFFIC.format(factor=road.travel_factor))
