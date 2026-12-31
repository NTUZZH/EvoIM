"""Rule structures written by hand, as policy programs."""

_THRESHOLDS = '''PARAMS = {{
    "tau_ins": ({ins}, "log"),
    "tau_rep": ({rep}, "log"),
    "tau_det": ({det}, "log"),
    "e_rep":   (3, 0, 15, "int"),
    "e_ins":   (2, 0, 7,  "int"),
    "share":   (0.5, 0.01, 1.0, "log"),
    "period":  (1, 1, 5,  "int"),
}}

def policy(assets, system, t, memory, c):
    {level}
    left = system["steps_left"]
    detected = assets["last_outcome"] == 1
    repair = (detected & (level > c["tau_det"]{x_rep}) & (left > c["e_rep"])) | (level > c["tau_rep"]{x_rep})
    due = (left > c["e_ins"]) & (t % c["period"] == 0)
    count = max(1, c["share"] * system["n"])
    inspect = top(level, count, (level > c["tau_ins"]{x_ins}) & ~repair) & due
    action = np.where(repair, REPAIR, np.where(inspect, INSPECT, NO_ACTION))
    return action, level
'''

RAW = _THRESHOLDS.format(ins="1e-3, 1e-6, 0.0316", rep="0.1, 1e-3, 2.0", det="1e-3, 1e-6, 0.316",
                         level='level = assets["pf"]', x_rep="", x_ins="")
MONEY = _THRESHOLDS.format(ins="1, 1e-3, 1e3", rep="10, 1e-2, 1e3", det="0.1, 1e-4, 1e2",
                           level='level = assets["cost_failure"] * assets["importance"] * assets["pf"]',
                           x_rep=' * assets["cost_repair"]', x_ins=' * assets["cost_inspect"]')

_LOOK = '''    {gain} = assets["{field}_3"]
    if c["{name}"] == 1:
        {gain} = assets["{field}_6"]
    if c["{name}"] == 2:
        {gain} = assets["{field}_12"]
    if c["{name}"] > 2:
        {gain} = assets["{field}_all"]
'''


def _look(gain, field, name):
    return _LOOK.format(gain=gain, field=field, name=name)


_HEAD = '''PARAMS = {{
    "a": (1.0, 0.03, 30.0, "log"),
    "b": (1.0, 0.03, 30.0, "log"),
    "c": (1.0, 0.01, 10.0, "log"),
{more}}}

def policy(assets, system, t, memory, c):
'''

_ACT = '''    net_repair = np.maximum(gain - c["a"] * assets["cost_repair"]{risk}, 0)
    net_inspect = np.where(net_repair > 0, 0, np.maximum(value - c["b"] * assets["cost_inspect"], 0))
{cap}    worth = system_sum(net_repair + net_inspect) > c["c"] * system["campaign_price"]
    action = np.where(net_repair > 0, REPAIR, np.where(net_inspect > 0, INSPECT, NO_ACTION))
    return np.where(worth, action, NO_ACTION), gain + value
'''

CB = (_HEAD.format(more='    "look": (2, 0, 3, "int"),\n') + _look("gain", "repair_gain", "look")
      + _look("value", "inspection_value", "look") + _ACT.format(risk="", cap=""))

CB_RISK = (_HEAD.format(more='    "d": (0.5, 0.0, 2.0, "linear"),\n    "look_rep": (2, 0, 3, "int"),\n'
                             '    "look_ins": (2, 0, 3, "int"),\n')
           + _look("gain", "repair_gain", "look_rep") + _look("value", "inspection_value", "look_ins")
           + _ACT.format(risk=' - c["d"] * assets["shared_risk"]', cap=""))

CB_CAP = (_HEAD.format(more='    "look": (2, 0, 3, "int"),\n    "share": (0.5, 0.01, 1.0, "log"),\n'
                            '    "period": (1, 1, 5, "int"),\n')
          + _look("gain", "repair_gain", "look") + _look("value", "inspection_value", "look")
          + _ACT.format(risk="", cap='''    chosen = top(net_inspect, max(1, c["share"] * system["n"])) & (t % c["period"] == 0)
    net_inspect = np.where(chosen, net_inspect, 0)
'''))

RULES = {"R-raw": RAW, "R-money": MONEY, "R-cb": CB, "R-cb+risk": CB_RISK, "R-cb+cap": CB_CAP}

# Written after the first results on the training systems (exploratory): they show which part of
# R-cb loses against the threshold rule.
_CAP_BOTH = '''    net_repair = np.where(top(net_repair, max(1, c["share_rep"] * system["n"])), net_repair, 0)
    net_inspect = np.where(net_repair > 0'''
CB_CAPS = (CB_CAP.replace('    net_inspect = np.where(net_repair > 0', _CAP_BOTH)
           .replace('    "share": (', '    "share_rep": (0.3, 0.01, 1.0, "log"),\n    "share": ('))

_MIXED_REPAIR = _HEAD.split('    "b"')[0] + '''    "look": (2, 0, 3, "int"),
    "tau_ins": (1e-3, 1e-6, 0.0316, "log"),
    "e_ins":   (2, 0, 7,  "int"),
    "share":   (0.5, 0.01, 1.0, "log"),
    "period":  (1, 1, 5,  "int"),
}}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
'''
GAIN_REPAIR = (_MIXED_REPAIR.format() + _look("gain", "repair_gain", "look") + '''    repair = gain > c["a"] * assets["cost_repair"]
    due = (system["steps_left"] > c["e_ins"]) & (t % c["period"] == 0)
    inspect = top(pf, max(1, c["share"] * system["n"]), (pf > c["tau_ins"]) & ~repair) & due
    return np.where(repair, REPAIR, np.where(inspect, INSPECT, NO_ACTION)), gain
''')

VALUE_INSPECT = ('''PARAMS = {
    "b": (1.0, 0.03, 30.0, "log"),
    "look": (2, 0, 3, "int"),
    "tau_rep": (0.1, 1e-3, 2.0, "log"),
    "tau_det": (1e-3, 1e-6, 0.316, "log"),
    "e_rep":   (3, 0, 15, "int"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    detected = assets["last_outcome"] == 1
    repair = (detected & (pf > c["tau_det"]) & (system["steps_left"] > c["e_rep"])) | (pf > c["tau_rep"])
''' + _look("value", "inspection_value", "look") + '''    inspect = (value > c["b"] * assets["cost_inspect"]) & ~repair
    return np.where(repair, REPAIR, np.where(inspect, INSPECT, NO_ACTION)), value
''')

EXPLORATORY = {"X-caps": CB_CAPS, "X-gain-repair": GAIN_REPAIR, "X-value-inspect": VALUE_INSPECT}
