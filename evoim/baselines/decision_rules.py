"""Heuristic decision rules of the reliability literature as policy programs.

Two published forms are written in the interface of ``evoim/program.py``; their parameters are constants that the
tuner optimizes.

``luque_straub``
    Luque and Straub (2019), Structural Safety 76, 68-80, in the wording of Section 3.1 of Bismut, Luque and Straub
    (2017), mediatum.ub.tum.de/doc/1451943, which lists the parameters of that method:

    1. inspection campaigns at fixed intervals;
    2. ``count`` components are inspected in every campaign, those with the highest failure probability first;
    3. when the failure probability of the system exceeds a threshold, one more component is inspected, and a
       campaign is carried out if none was planned;
    4. a component is repaired when the measured damage exceeds a repair criterion, which is 0 in the paper, so
       that every detection is repaired.

``bismut_straub``
    Bismut and Straub (2021), Reliability Engineering & System Safety 215, 107891 (arXiv 2102.06016), Sections
    4.3 and 5.5: a campaign takes place at fixed intervals and, in addition, when the annual failure probability of
    the system exceeds a threshold. ``count`` components are inspected in the order of the prioritization index
    PI = SEI ** eta * Pr(failure of the component). Every detection is repaired.

Two variants use options that the 2021 paper names but does not optimize:

``bismut_straub_repair``
    adds the repair threshold (Section 5.5, "can also be included as a heuristic parameter");
``bismut_straub_cost``
    adds a factor for the inspection cost with its own exponent to the index (end of Section 4.3). It is used for
    wind farms, where the levels have different costs.

Translation to the benchmarks
-----------------------------
* The first campaign takes place after one interval, and an interval equal to the horizon means that no campaign
  is planned. With a threshold of 1 and equal priorities of the expert heuristic of IMP-MARL, the forms contain
  that heuristic as a special case.
* SEI is the increase of the system failure probability when only this component has failed. In a system that
  tolerates one failure it is 0 for every component. The programs use ``importance``, the derivative of the system
  failure probability with respect to the failure probability of the component, which equals SEI when all other
  components are intact.
* The annual failure probability of the system is the increase of its failure probability in the coming year if
  nothing is done, computed to first order from the failure probabilities of the components.
* The benchmarks report detection but no damage size. The repair threshold acts on the expected damage state after
  the detection. A repair follows in the year after the detection, because outcomes are known after the step.
* The paper repeats the optimization after each campaign; the constants are fixed here, as for all other rules.
"""
from __future__ import annotations

LUQUE_STRAUB = '''PARAMS = {{
    "interval": ({interval}, 1, {horizon}, "int"),
    "p_th": (0.02, 1e-7, 1.0, "log"),
    "count": ({count}, 1, {n}, "int"),
}}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    planned = (t > 0) and (t % c["interval"] == 0)
    exceeded = system["pf_sys"] > c["p_th"]
    campaign = planned | exceeded
    inspect = top(pf, c["count"] + exceeded) & campaign
    action = np.where(inspect, INSPECT, NO_ACTION)
    return np.where(assets["last_outcome"] == 1, REPAIR, action), pf
'''

_BISMUT_STRAUB = '''PARAMS = {{
    "interval": ({interval}, 1, {horizon}, "int"),
    "p_th": (0.02, 1e-7, 1.0, "log"),
    "count": ({count}, 1, {n}, "int"),
    "eta": (1.3, 0.0, 3.0, "linear"),<params>
}}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    annual = system_sum(assets["importance"] * (assets["pf_next"] - pf))
    planned = (t > 0) and (t % c["interval"] == 0)
    campaign = planned | (annual > c["p_th"])
    index = assets["importance"] ** c["eta"] * pf<index>
    action = np.where(top(index, c["count"]) & campaign, INSPECT, NO_ACTION)
    repair = assets["last_outcome"] == 1<repair>
    return np.where(repair, REPAIR, action), index
'''


def _variant(params="", index="", repair="") -> str:
    return _BISMUT_STRAUB.replace("<params>", params).replace("<index>", index).replace("<repair>", repair)


_D_REP = '\n    "d_rep": (0.1, 0.0, 1.0, "linear"),'
_ABOVE = '\n    repair = repair & (assets["cond_mean"] > c["d_rep"])'
_ZETA = '\n    "zeta": (1.0, 0.0, 3.0, "linear"),'
_PER_COST = ' / assets["cost_inspect"] ** c["zeta"]'

FORMS = {
    "luque_straub": LUQUE_STRAUB,
    "bismut_straub": _variant(),
    "bismut_straub_repair": _variant(_D_REP, "", _ABOVE),
    "bismut_straub_cost": _variant(_D_REP + _ZETA, _PER_COST, _ABOVE),
}
PAPER_OPTIMUM = {"interval": 7, "p_th": 0.02, "eta": 1.3}         # Bismut and Straub (2021), Table 2
PAPER_SHARE = 9 / 22                                             # inspected share of the components, same table


def forms_for(family: str) -> list[str]:
    """Names of the forms that apply to a family; the cost factor needs components with different costs."""
    return [f for f in FORMS if family == "owf" or f != "bismut_straub_cost"]


def decision_rule(form: str, n: int, horizon: int) -> str:
    """Program text of a form for a system with ``n`` components, with the optimum of the 2021 paper as constants."""
    return FORMS[form].format(interval=PAPER_OPTIMUM["interval"], count=max(1, round(PAPER_SHARE * n)), n=max(n, 2),
                              horizon=horizon)


def start_constants(form: str, constants: dict, interval: int, count: int) -> list[dict]:
    """Two starting points for the tuner: the optimum of the paper and the expert heuristic of the benchmark."""
    expert = {**constants, "interval": interval, "count": count, "p_th": 1.0, "eta": 0.0, "d_rep": 0.0, "zeta": 0.0}
    return [dict(constants), {name: expert[name] for name in constants}]
