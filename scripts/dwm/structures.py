"""Fixed set of rule structures for the study without a language model.

A structure combines one inspection condition, one repair condition, an optional end of the actions before the end of
the horizon and, for wind farms, an optional restriction to the upper level. Nine inspection conditions with four
repair conditions each give 36 structures. The starting constants are rough on purpose; the tuner replaces them.
"""
from __future__ import annotations

INSPECT = {                                           # name: (condition, constants)
    "period": ('(t >= c["start"]) & ((t - c["start"]) % c["period"] == 0) & (pf >= 0)', ("start", "period")),
    "belief": ('pf > c["look"]', ("look",)),
    "next": ('assets["pf_next"] > c["look"]', ("look",)),
    "outcome": ('assets["p_detect"] > c["chance"]', ("chance",)),
    "highest": ('top(pf, c["count"]) & (t % c["period"] == 0)', ("count", "period")),
    "waiting": ('(assets["steps_since_inspection"] >= c["period"]) & (pf > c["look"])', ("period", "look")),
    "importance": ('assets["pf_next"] * assets["importance"] > c["look"]', ("look",)),
    "condition": ('assets["cond_mean"] > c["damage"]', ("damage",)),
    "renewal": ('np.minimum(assets["steps_since_inspection"], assets["steps_since_repair"]) >= c["period"]', ("period",)),
}
REPAIR = {
    "detection": ("found", ()),
    "confirmed": ('found & (pf > c["act"])', ("act",)),
    "belief": ('pf > c["act"]', ("act",)),
    "either": ('(found & (pf > c["act"])) | (pf > c["limit"])', ("act", "limit")),
    "next": ('assets["pf_next"] > c["act"]', ("act",)),
    "importance": ('assets["pf_next"] * assets["importance"] > c["act"]', ("act",)),
    "condition": ('assets["cond_mean"] > c["worn"]', ("worn",)),
    "twice": ('(seen >= 2) | (pf > c["act"])', ("act",)),
}
CONSTANTS = {
    "start": '(3, 0, 12, "int")', "period": '(4, 1, 12, "int")', "count": '({half}, 1, {n}, "int")',
    "look": '(1e-3, 1e-7, 1e-1, "log")', "chance": '(0.1, 1e-3, 0.95, "log")', "damage": '(0.3, 0.0, 1.0, "linear")',
    "act": '(1e-2, 1e-6, 0.5, "log")', "limit": '(0.1, 1e-4, 1.0, "log")', "worn": '(0.6, 0.0, 1.0, "linear")',
    "last_look": '(3, 0, 12, "int")', "last_repair": '(3, 0, 12, "int")',
}


def program(inspect: str, repair: str, stop: bool, upper: bool, n: int) -> str:
    """Program text of one structure."""
    look, names = INSPECT[inspect]
    act, more = REPAIR[repair]
    names = [*names, *more, *(("last_look", "last_repair") if stop else ())]
    lines = ["PARAMS = {"] + [f'    "{x}": {CONSTANTS[x].format(n=n, half=max(1, n // 2))},' for x in names] + ["}", ""]
    lines += ["def policy(assets, system, t, memory, c):", '    pf = assets["pf"]', '    found = assets["last_outcome"] == 1']
    if repair == "twice":
        lines += ['    seen = np.where(assets["steps_since_repair"] == 0, 0, memory.get("seen", np.zeros(pf.shape))) + found',
                  '    memory["seen"] = seen']
    lines += [f"    repair = {act}", f"    inspect = {look}"]
    if stop:
        lines += ['    repair = repair & (system["steps_left"] > c["last_repair"])',
                  '    inspect = inspect & (system["steps_left"] > c["last_look"])']
    if upper:
        lines += ['    repair = repair & (assets["level"] == 0)', '    inspect = inspect & (assets["level"] == 0)']
    lines += ["    return np.where(repair, REPAIR, np.where(inspect, INSPECT, NO_ACTION)), pf", ""]
    return "\n".join(lines)


def structures(setting) -> dict[str, str]:
    """Name and program text of the 36 structures for a setting of the registry."""
    out = {}
    for a, inspect in enumerate(INSPECT):
        for b in range(4):
            repair = list(REPAIR)[(a + 2 * b) % len(REPAIR)]
            stop, upper = (a + b) % 2 == 0, setting.family == "owf" and b < 2
            name = f"{inspect}/{repair}" + ("/stop" if stop else "") + ("/upper" if upper else "")
            out[name] = program(inspect, repair, stop, upper, setting.n)
    return out
