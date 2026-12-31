"""Initial population: the expert heuristic of the benchmark, "no action" and a threshold rule."""
from __future__ import annotations

from evoim.envs.base import INSPECT, MAJOR_REPAIR, REPAIR, REPLACE

NO_ACTION = """PARAMS = {}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    return np.full(pf.shape, NO_ACTION), pf
"""

THRESHOLD = """PARAMS = {
    "tau_ins": (1e-3, 1e-6, 1e-1, "log"),
    "tau_rep": (1e-3, 1e-6, 5e-1, "log"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    detected = assets["last_outcome"] == 1
    action = np.where(pf > c["tau_ins"], INSPECT, NO_ACTION)
    action = np.where(detected & (pf > c["tau_rep"]), REPAIR, action)
    return action, pf
"""

HEURISTIC = """PARAMS = {{
    "interval": ({interval}, 1, {horizon}, "int"),
    "count":    ({count}, 1, {n}, "int"),
}}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    due = (t > 0) and (t % c["interval"] == 0)
    action = np.where(due & top(pf, c["count"]), INSPECT, NO_ACTION)
    action = np.where(assets["last_outcome"] == 1, REPAIR, action)
    return action, pf
"""

HEURISTIC_ROAD = """PARAMS = {{
    "interval":  ({interval}, 1, {horizon}, "int"),
    "threshold": ({threshold}, 1, 4, "int"),{top_line}
}}

def policy(assets, system, t, memory, c):
    observed = assets["obs"]
    priority = {priority}
    action = np.where(t % c["interval"] == 0, INSPECT, np.full(observed.shape, NO_ACTION))
    action = np.where(observed >= c["threshold"], REPAIR, action){top_code}
    return action, priority
"""
_TOP_LINE = '\n    "top_k":     ({top_k}, 1, {n}, "int"),'
_TOP_CODE = """
    chosen = top(priority, c["top_k"]) | (system["steps_until_renewal"] <= 1)
    action = np.where(chosen, action, NO_ACTION)"""


def heuristic_program(family: str, n: int, horizon: int, constants: dict) -> str:
    """Expert heuristic of the benchmark in the program format.

    k-out-of-n systems and wind farms: ``interval`` and ``count``. Roads: ``interval``, ``threshold`` and, for
    settings with a budget, ``top_k`` and ``priority`` ("traffic", "length" or "-length"). Without a budget the
    priority has no effect.
    """
    if family != "road":
        return HEURISTIC.format(interval=int(constants["interval"]), count=int(constants["count"]),
                                horizon=horizon, n=max(n, 2))
    key = constants.get("priority", "length")
    priority = f'{"-" if key.startswith("-") else ""}assets["{key.lstrip("-")}"]'
    top_k = constants.get("top_k")
    return HEURISTIC_ROAD.format(
        interval=int(constants["interval"]), threshold=int(constants["threshold"]), horizon=horizon,
        priority=priority, top_line=_TOP_LINE.format(top_k=int(top_k), n=n) if top_k else "",
        top_code=_TOP_CODE if top_k else "")


def threshold_program(asset_fields, actions=(0, INSPECT, REPAIR)) -> str:
    """Threshold rule with the actions that the family has.

    With inspections that return a detection, the rule inspects above one constant and repairs after a detection above
    a second one. In all other families it acts on the expected condition: it inspects above the first constant, where
    inspections exist, and repairs above the second one. A family without repairs replaces instead. Where a
    replacement is the only action stronger than a repair, a third constant on the failure probability triggers it,
    because a repair may not end a failure.
    """
    if "last_outcome" in asset_fields and {INSPECT, REPAIR} <= set(actions):
        return THRESHOLD
    params, lines = [], []
    if INSPECT in actions:
        params.append('"tau_ins": (0.2, 0.0, 1.0, "linear")')
        lines.append(("condition > c[\"tau_ins\"]", "INSPECT"))
    if REPAIR in actions or REPLACE in actions:
        params.append('"tau_rep": (0.4, 0.0, 1.0, "linear")')
        lines.append(("condition > c[\"tau_rep\"]", "REPAIR" if REPAIR in actions else "REPLACE"))
    if {REPAIR, REPLACE} <= set(actions) and MAJOR_REPAIR not in actions:
        params.append('"tau_new": (0.5, 0.0, 1.0, "linear")')
        lines.append(("assets[\"pf\"] > c[\"tau_new\"]", "REPLACE"))
    if not lines:
        raise ValueError(f"no threshold rule for the actions {tuple(actions)}")
    logic = [f"    action = np.where({condition}, {action}, {'action' if j else 'NO_ACTION'})"
             for j, (condition, action) in enumerate(lines)]
    return "\n".join(["PARAMS = {", *(f"    {p}," for p in params), "}", "",
                      "def policy(assets, system, t, memory, c):", '    condition = assets["cond_mean"]', *logic,
                      "    return action, condition"]) + "\n"


def initial_programs(heuristic: str | None, asset_fields, actions=(0, INSPECT, REPAIR)) -> list[tuple[str, str]]:
    """Pairs of name and program text; ``actions`` holds the action codes of the environment."""
    out = [("expert_heuristic", heuristic)] if heuristic else []
    out.append(("no_action", NO_ACTION))
    out.append(("threshold", threshold_program(asset_fields, actions)))
    return out
