"""Two worked decisions of the printed rule: writes paper/tables/tab_worked.tex.

Systems: the k-out-of-n system of Figs. (b, c) of fig_rule and a wind farm of two turbines, both unseen. Episode 0 of the score stream,
simulated with the printed rule from the first step to the step shown, in which some components are repaired, some inspected and some
left alone. All quantities are read from the simulator; the actions computed here are checked against those of the program.
"""
import sys

from w2style import *

sys.path.insert(0, str(ROOT / "scripts/population"))
from printed_rule import program  # noqa: E402
from setup import systems  # noqa: E402

from evoim.evaluator import Rule  # noqa: E402
from evoim.population import search  # noqa: E402

A, W, B, M = 3.91, 0.473, 10.2, 3.42
CASES = (("pop_test_struct_uc_15", 12), ("pop_test_owf_05", 8))            # system, step counted from 1 as in the figure
ACTION = {0: "None", 1: "Inspect", 2: "Repair"}


def decision(system, step):
    """State of episode 0 at the step, one row per component, and the two sides of the campaign condition."""
    env, rule = search.make_env(system), Rule(program())
    env.reset(200, "score", 0)
    rule.start()
    while env.t < step - 1:
        env.step(*rule(*env.features(), env.t))
    assets, table = env.features()
    action = np.array(rule(assets, table, env.t)[0])[0]
    x = {k: np.array(assets[k], dtype=float)[0] for k in ("pf", "repair_gain_6", "inspection_value_6", "risk_wait_6", "shared_risk",
                                                         "cost_repair", "cost_inspect", "level")}
    one_unit = system.family == "struct_uc"
    rank = np.argsort(np.argsort(-x["repair_gain_6"], kind="stable"), kind="stable")
    discount = np.exp(-rank / max(system.n - system.k, 1)) if one_unit else 1.0
    d = pd.DataFrame(dict(level=x["level"].astype(int), p=100 * x["pf"], full_gain=x["repair_gain_6"], gain=x["repair_gain_6"] * discount,
                          hurdle=(A + (1 - A) * x["level"]) * x["cost_repair"] + W * x["shared_risk"],
                          value=x["inspection_value_6"] + 0.5 * x["risk_wait_6"], full=B * x["cost_inspect"],
                          repair_price=x["cost_repair"], inspection_price=x["cost_inspect"], action=action))
    price = float(table["campaign_price"])
    d["limit"] = d.full * (0.5 if system.campaign else 1.0)
    repair = d.gain > d.hurdle
    d["surplus"] = np.maximum(d.value - d.full, 0) * ~repair
    collected, needed = d.surplus.sum(), M * system.n / (system.n + 2) * price
    inspect = (d.value > d.limit) & ~repair & (collected > needed)
    assert (np.where(repair, 2, np.where(inspect, 1, 0)) == action).all(), system.name
    return d, collected, needed, price


def number(v, digits=1):
    text = f"{v:.{digits}f}"
    return f"$-${text[1:]}" if text.startswith("-") else text


def line(label, r):
    chance = np.format_float_positional(r.p, precision=2, fractional=False, trim="k")
    surplus = "--" if r.action == 2 else number(r.surplus)
    return " & ".join([label, chance, number(r.gain), number(r.hurdle), number(r.value), number(r.limit), surplus, ACTION[r.action]]) + r" \\"


def total(collected, needed):
    return rf"\multicolumn{{6}}{{@{{}}l}}{{Sum of the surpluses (limit for opening a campaign: {number(needed)})}} & {number(collected)} & \\"


known = {s.name: s for s in systems("test")}
rows = []
for name, step in CASES:
    s = known[name]
    d, collected, needed, price = decision(s, step)
    assert s.campaign and set(d.action) == {0, 1, 2}
    print(name, "step", step, d.round(3).to_string(), f"\ncollected {collected:.3f}, needed {needed:.3f}, campaign price {price:.3f}")
    if s.family == "struct_uc":
        rest = d[d.action == 0]
        assert np.allclose(rest.p, rest.p.iloc[0]) and np.allclose(rest.value, rest.value.iloc[0]) and rest.gain.max() < 0.2
        r = d.iloc[0]
        rows.append(rf"\multicolumn{{8}}{{@{{}}l}}{{\textit{{{s.k}-out-of-{s.n} system, Step {step}; prices: repair {r.repair_price:.0f}, "
                    rf"inspection {r.inspection_price:.2f}, campaign {price:.2f}}}}} \\")
        rows += [line(f"Component {i + 1}", d.iloc[i]) for i in d.index[d.action > 0]]
        rows.append(line(f"Each of the other {len(rest)}", rest.loc[rest.gain.idxmax()]))
        rows += [total(collected, needed), r"\midrule"]
    else:
        a, b = d.iloc[0], d.iloc[1]
        rows.append(rf"\multicolumn{{8}}{{@{{}}l}}{{\textit{{Wind farm with two turbines, Step {step}; prices: repair {a.repair_price:.0f} and "
                    rf"{b.repair_price:.0f}, inspection {a.inspection_price:.2f} and {b.inspection_price:.2f}, campaign {price:.2f}}}}} \\")
        rows += [line(f"Turbine {i // 2 + 1}, Level {i % 2 + 1}", d.iloc[i]) for i in d.index]
        rows.append(total(collected, needed))


header = " & ".join(["Component", r"(\%)", "Gain", "Required", "Value", "Limit", "Surplus", "Action"]) + r" \\"
(TABLES / "tab_worked.tex").write_text("\n".join([
    r"\begin{table}[tbp]", r"\centering", r"\caption{Decisions of the printed rule in two unseen systems, in the cost units of the benchmark}", r"\label{tab:worked}",
    r"\begin{tabular}{@{}lrrrrrrl@{}}", r"\toprule",
    r" & $p_i$ & \multicolumn{2}{c}{Repair} & \multicolumn{3}{c}{Inspection} & \\", r"\cmidrule(lr){3-4}\cmidrule(lr){5-7}",
    header, r"\midrule", *rows, r"\bottomrule", r"\end{tabular}", "", r"\vspace{4pt}", r"\noindent\begin{minipage}{\textwidth}",
    rf"\textit{{\textbf{{Note:}} Gain is the gain of a repair after the discount by rank. Required is the gain that a repair must exceed, {A} times the repair price (1 at Level 2 of a turbine) "
    rf"plus {W} times the shared risk. Value is the inspection value plus half of the risk of waiting, and Limit is {B / 2:.1f} times the inspection price. "
    rf"Surplus is the value above {B} times the inspection price. Pairs of prices refer to Levels 1 and 2.}}",
    r"\end{minipage}", r"\end{table}"]) + "\n")
