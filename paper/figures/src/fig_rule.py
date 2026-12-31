"""The portable rule as a program, and what it decides on one unseen system.

fig_rule      (a) program text; (b, c) share of the components inspected and repaired per step, portable against best hand-written rule
fig_rule_alt  (a) program text; (b) actions in the plane of the two decision quantities relative to their prices

System of (b, c): the k-out-of-n system of the class "medium" (11 to 40 components) on which the saving of the printed rule against the
cost-benefit rule with limited inspections is closest to the saving over all 50 unseen systems. Both rules see the same 2,000 episodes
(score stream, episodes 0 to 1,999, common random numbers) as in the scores of the paper. The simulated costs are checked against per_system.csv.
"""
import re
import sys

from matplotlib.lines import Line2D
from w2style import *

sys.path.insert(0, str(ROOT / "scripts/population"))
from printed_rule import PRINTED, PRUNED, check  # noqa: E402
from setup import RULES, load_program, population_constants, systems as described  # noqa: E402

from evoim.evaluator import Rule, evaluate  # noqa: E402
from evoim.population import search  # noqa: E402

EPISODES = 2000
check(50)
SYSTEMS = {s.name: s for s in described("test")}
table = pd.read_csv(DATA / "per_system.csv")
printed = table[(table.arm == "cost units, Sonnet") & (table.seed == 3) & (table.variant == "pruned")].set_index("system")
hand = table[table.arm == "R-cb+cap"].set_index("system")
saving = 1 - printed.normalized / hand.normalized
overall = 1 - printed.normalized.mean() / hand.normalized.mean()
medium = (printed.family == "struct_uc") & (printed.stratum == "medium")
CHOSEN = (saving[medium] - overall).abs().idxmin()
RULE = {"portable": Rule(load_program(PRUNED.read_text())),
        "hand": Rule(load_program(RULES["R-cb+cap"]), population_constants()["R-cb+cap"]["constants"])}


def simulate(name, rule, episodes, look=None):
    """Actions (steps, episodes, components) on the score stream; ``look`` reads further values before each step."""
    env, out, more = search.make_env(SYSTEMS[name]), [], []
    env.reset(episodes, "score", 0)
    rule.start()
    while not env.done:
        assets, system = env.features()
        action = np.array(rule(assets, system, env.t)[0])
        if look:
            more.append(look(assets, system))
        out.append(action)
        env.step(action)
    return np.array(out), more


# ------------------------------------------------------------------------------------------ panel a
SIZE, STEP = 8.5, 11.3                                 # points: type size and distance of the lines


def program(fig, left, top):
    """The printed rule in the body face; the two decision lines carry the colors of the actions."""
    h = fig.get_figheight() * 72
    for i, line in enumerate(PRINTED.rstrip("\n").split("\n")):
        x, y = left + (len(line) - len(line.lstrip())) * 2.6 / (fig.get_figwidth() * 72), top - i * STEP / h
        for part in re.split(r"(\b(?:def|return)\b|^inspect\b|^repair\b|\bREPAIR \* repair\b|\bINSPECT \* inspect\b)", line.strip()):
            if not part:
                continue
            color = REPAIR if "repair" in part and part in ("repair", "REPAIR * repair") else INSPECT if part in ("inspect", "INSPECT * inspect") else BLACK
            bold = part in ("def", "return") or color != BLACK
            space = len(part) - len(part.lstrip()) if part.strip() else 0
            t = fig.text(x + space * 2.1 / (fig.get_figwidth() * 72), y, part.strip().replace(" * ", " ∗ ").replace(" - ", " − ").replace("(-", "(−"),
                         fontsize=SIZE, fontweight="bold" if bold else "normal", color=color, ha="left", va="baseline")
            x = t.get_window_extent(fig.canvas.get_renderer()).x1 / fig.bbox.width + (len(part) - len(part.rstrip())) * 2.1 / (fig.get_figwidth() * 72)


HEIGHT = 3.1
LEFT, RIGHT = 0.632, 0.988


def start():
    fig = plt.figure(figsize=(WIDTH, HEIGHT), dpi=300)            # the text is measured at the resolution of the PNG
    fig.text(0.004, 0.955, "(a)", fontsize=10, fontweight="bold")
    program(fig, 0.004, 0.955 - 0.066)
    return fig


# ------------------------------------------------------------------------------------------ the figure
rows = [dict(panel="a", quantity=line) for line in PRINTED.rstrip("\n").split("\n")]
share = {}
for key, rule in RULE.items():
    actions, _ = simulate(CHOSEN, rule, EPISODES)
    share[key] = {code: (actions == code).mean((1, 2)) for code in (1, 2)}
    cost = evaluate(rule.program, rule.constants, search.make_env(SYSTEMS[CHOSEN]), EPISODES, "score").mean
    stored = (printed if key == "portable" else hand).cost[CHOSEN]
    assert np.isclose(cost, stored, rtol=1e-5), (key, cost, stored)
fig = start()
axes = [fig.add_axes([LEFT, 0.608, RIGHT - LEFT, 0.297]), fig.add_axes([LEFT, 0.205, RIGHT - LEFT, 0.297])]
shown = (("portable", "Portable rule", PORTABLE), ("hand", "Hand-written rule", HAND))
STYLE = {PORTABLE: dict(lw=1.5, ms=3.9, zorder=4), HAND: dict(lw=1.1, ms=3.2, zorder=3)}
for ax, code, letter, label in zip(axes, (1, 2), "bc", ("Components\ninspected, %", "Components\nrepaired, %")):
    for key, name, color in shown:
        v = 100 * share[key][code]
        steps = np.arange(1, v.size + 1)
        ax.plot(steps, v, color=color, marker=MARKER[color], mew=0, clip_on=False, **STYLE[color])
        rows += [dict(panel=letter, system=CHOSEN, rule=name, step=s, quantity=label.replace("\n", " "), value=x) for s, x in zip(steps, v)]
    ax.set(xlim=(0.5, steps[-1] + 0.5), xticks=[1, 5, 10, 15, 20, 25, 30], ylim=(0, None), ylabel=label)
    ax.yaxis.set_label_coords(-0.115, 0.5)
    fig.text(LEFT - 0.092, ax.get_position().y1 + 0.05, f"({letter})", fontsize=10, fontweight="bold")
axes[0].set(yticks=[0, 50, 100], xticklabels=[])
axes[1].set(yticks=[0, 2, 4, 6, 8], xlabel="Step")
legend_below(fig, [(Line2D([], [], color=c, marker=MARKER[c], mew=0, **STYLE[c]), n) for _, n, c in shown], x=(LEFT + RIGHT) / 2, y=0.04, fontsize=8.5, columnspacing=1.2, handlelength=1.6)
save(fig, "fig_rule", rows)
print(f"{CHOSEN}: {SYSTEMS[CHOSEN]}; saving {100 * saving[CHOSEN]:.2f}%, all systems {100 * overall:.2f}%")

# ------------------------------------------------------------------------------------------ the alternative
a, b = 3.91, 10.2
PLANE = [n for n in SYSTEMS if SYSTEMS[n].family == "struct_uc" and SYSTEMS[n].stratum == "medium" and SYSTEMS[n].campaign]


def quantities(assets, system):
    g = assets["repair_gain_6"]
    rank = np.argsort(np.argsort(-g, axis=1, kind="stable"), axis=1, kind="stable")      # ties as in the interface of the rules
    net = g * np.exp(-rank / max(system["tolerated"], 1)) - 0.473 * assets["shared_risk"]
    return np.array([net / assets["cost_repair"], (assets["inspection_value_6"] + 0.5 * assets["risk_wait_6"]) / assets["cost_inspect"]])


points = []
for name in PLANE:
    actions, more = simulate(name, RULE["portable"], 40, quantities)
    x, y = (np.array(more)[:, j] for j in (0, 1))
    points.append(pd.DataFrame(dict(panel="alt b", system=name, step=np.broadcast_to(np.arange(1, len(x) + 1)[:, None, None], x.shape).ravel(),
                                    action=actions.ravel(), repair_ratio=x.ravel(), inspection_ratio=y.ravel())))
points = pd.concat(points)
assert ((points.action == 2) == (points.repair_ratio > a)).all()
fig = start()
ax = fig.add_axes([LEFT + 0.01, 0.135, RIGHT - LEFT - 0.01, 0.72])
for code, name, color in ((0, "No action", NO_ACTION), (1, "Inspect", INSPECT), (2, "Repair", REPAIR)):
    d = points[points.action == code]
    ax.plot(d.repair_ratio, d.inspection_ratio, "o", ms=2.2, mew=0, color=color, alpha=0.45, rasterized=True, label=name)
ax.set_xscale("symlog", linthresh=1); ax.set_yscale("symlog", linthresh=1)
ax.axvline(a, color=BLACK, lw=0.8)
ax.plot([-100, a], [b, b], color=BLACK, lw=0.8); ax.plot([-100, a], [b / 2, b / 2], color=BLACK, lw=0.8, ls=(0, (4, 2)))
ax.set(xlabel="Net repair gain / repair price", ylabel="Inspection value / inspection price")
ax.set_xlim(points.repair_ratio.min() * 1.2, points.repair_ratio.max() * 1.2); ax.set_ylim(points.inspection_ratio.min() - 0.3, points.inspection_ratio.max() * 1.2)
fig.legend(*ax.get_legend_handles_labels(), loc="upper right", bbox_to_anchor=(RIGHT + 0.01, 1.0), ncol=3, markerscale=2, handletextpad=0.1, columnspacing=1.0)
fig.text(LEFT - 0.072, 0.955, "(b)", fontsize=10, fontweight="bold")
save(fig, "fig_rule_alt", points)
for name in ("fig_rule_alt.pdf", "fig_rule_alt_data.csv"):
    (FIGURES / name).unlink()
