"""The portable rule of seed 3 as it is printed in the paper, and the check that it is the pruned rule.

PRINTED is the text of the figure. ``program()`` binds its names to the fields of the interface; ``check()`` simulates it next to
the pruned rule and compares every action on training and unseen systems.

    python scripts/population/printed_rule.py
"""
import re

import numpy as np

from setup import OUT, load_program, systems  # isort: skip

from evoim.evaluator import Rule, evaluate
from evoim.population import search

PRUNED = OUT / "rules/population_cost__population__full__claude-sonnet-5-6__s3__pruned.py"
PRINTED = """\
def policy(components, system):
    a, w, b, m = 3.91, 0.473, 10.2, 3.42

    rank = argsort(argsort(-repair_gain))
    gain = repair_gain * exp(-rank * single_unit / max(tolerated, 1))
    hurdle = (a + (1 - a) * level) * repair_price
    net = gain - hurdle - w * shared_risk
    repair = net > 0

    value = inspection_value + 0.5 * waiting_risk
    price = b * inspection_price
    collected = sum(max(value - price, 0) * ~repair)
    size = n / (n + 2)
    open_campaign = collected > m * size * campaign_price
    share = 1 - 0.5 * has_campaign_price
    inspect = (value > share * price) & ~repair & open_campaign

    return REPAIR * repair + INSPECT * inspect
"""
FIELDS = {"repair_gain": "assets['repair_gain_6']", "level": "assets['level']", "repair_price": "assets['cost_repair']",
          "shared_risk": "assets['shared_risk']", "inspection_value": "assets['inspection_value_6']", "waiting_risk": "assets['risk_wait_6']",
          "inspection_price": "assets['cost_inspect']", "single_unit": "(system['units'] == 1)", "tolerated": "system['tolerated']",
          "n": "system['n']", "campaign_price": "system['campaign_price']", "has_campaign_price": "system['campaign_cost']",
          "argsort": "np.argsort", "exp": "np.exp", "max": "np.maximum", "sum": "system_sum", "open_campaign": "worth"}


def program():
    """The printed text as a program of the interface: only names are replaced."""
    head, body = PRINTED.split("\n", 2)[1:]
    names, values = (x.split(", ") for x in head.strip().split(" = "))
    spec = {k: f"({v}, 0.01, 100.0, 'log')" for k, v in zip(names, values)}
    body = re.sub(r"[A-Za-z_]\w*", lambda x: f"c['{x[0]}']" if x[0] in spec else FIELDS.get(x[0], x[0]), body)
    body = body.replace("return REPAIR * repair + INSPECT * inspect", "return REPAIR * repair + INSPECT * inspect, assets['pf']")
    params = "PARAMS = {" + ", ".join(f"'{k}': {v}" for k, v in spec.items()) + "}"
    return load_program(f"{params}\n\ndef policy(assets, system, t, memory, c):\n{body}")


def check(episodes=200):
    printed, pruned = Rule(program()), Rule(load_program(PRUNED.read_text()))
    steps = 0
    for s in systems():
        env = search.make_env(s)
        env.reset(episodes, "score", 0)
        printed.start(), pruned.start()
        while not env.done:
            assets, system = env.features()
            x, y = printed(assets, system, env.t), pruned(assets, system, env.t)
            assert (x[0] == y[0]).all(), (s.name, env.t)
            steps += x[0].size
            env.step(*y)
    return steps


if __name__ == "__main__":
    print(program().render())
    print(f"identical actions in {check():,} component-steps, {len(systems())} systems, 200 episodes of the score stream each")
