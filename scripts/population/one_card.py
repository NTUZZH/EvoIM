"""Problem card of a single system: the facts of the population card, with the values of this system (Study 3)."""
from pathlib import Path

HERE = Path(__file__).parent


def card(system, env) -> str:
    text = (HERE / "card.txt").read_text()
    farm = system.family == "owf"
    blocks = text.split("\n\n")
    head = "Task: one rule for one system. The size and the prices are fixed and are also inputs of the rule."
    if farm:
        family = (f"System: a wind farm with n = {system.n} components, two per turbine, ordered turbine by turbine: level 0, level 1. One turbine is one unit. A\n"
                  "turbine fails when level 0, level 1 or a third level, which cannot be acted on, fails. 20 steps.")
        course = "; ".join(f"level {j}: " + ", ".join(f"{x:.2g}" for x in env.idle[j]) for j in (0, 1))
        price = (f"inspection {env.inspect[0]:.4g} at level 0 and {env.inspect[1]:.4g} at level 1; repair 10 at level 0 and 30 at level 1; failure F = "
                 f"{env.failure_price:.4g} per turbine")
        pay = "with at least one inspection or one repair at level 1"
    else:
        family = (f"System: a k-out-of-n system with n = {system.n} components of one type, one unit. It works while at most tolerated = {system.n - system.k} of its\n"
                  "components have failed. 30 steps.")
        course = ", ".join(f"{x:.2g}" for x in env.idle[0])
        price = f"inspection {env.cost_inspect:.4g}; repair 20; failure F = {env.failure_price:.4g}"
        pay = "with at least one inspection or repair"
    campaign = f"Campaign price {env.campaign_price:.4g}, paid once per step for the whole system in every step\n{pay}." if system.campaign else "No campaign price."
    steps = "Course of a step:" + blocks[2].split("Course of a step:")[1]
    risk = blocks[4].split("\n{quantities}\n")[0]
    return "\n\n".join([
        head, family + "\nCosts of step t are multiplied by 0.95^t.",
        "Deterioration: fatigue damage of a component grows over time and is hidden. pf is the current probability that a component has failed, given all\n"
        "actions and inspection outcomes so far. The speed of the damage growth depends on the number of steps since the last repair. When no action\n"
        f"is ever taken, pf after 5, 10 and 20 steps is {course}.\n" + steps,
        f"Prices: {price}. {campaign}\nAn inspection returns detection or no detection. The probability of a detection grows with the damage; p_detect is its current value. After a repair\n"
        "the component returns to the damage distribution of a new component.",
        risk + "\n" + (HERE / "quantities.txt").read_text().rstrip("\n"),
        "Objective: lowest expected total discounted cost. The report divides it by a fixed reference cost of this system, the lowest cost of five fixed rules whose\n"
        "constants were tuned for it."]) + "\n"
