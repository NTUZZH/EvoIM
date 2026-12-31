"""Why a fixed threshold suits one system only, and how the decision quantities compare benefits with prices.

(a) Repair threshold of Eq. (threshold), tau = a c_R / (F I) with a = 1, against the price ratio c_R / F, for three k-out-of-n systems. The
    importance I of a component does not depend on its own failure probability, so tau is exact for a given state of the other components; here
    all of them have the failure probability OTHERS. The range of the price ratio is that of the k-out-of-n systems of the population.
(b) Risk cost that one component adds over the next steps without action, W(h), and after a repair now, W(h) - G(h). At h = 6 the two
    curves give the risk of waiting W (height of the first) and the gain of a repair G (distance between them).
(c) Net gain of a repair in the next step for both inspection outcomes, and the expected net gain of the best decision with and without the
    outcome. The distance between the last two is the value of an inspection V.

Component of (b, c): second level of a turbine in an unseen wind farm without campaign price, after STEP steps without any action. All values
come from the simulator that serves the rules; W, G, and V are the inputs risk_wait_6, repair_gain_6, and inspection_value_6 of a rule.
"""
import sys
from math import comb

from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
from w2style import *

sys.path.insert(0, str(ROOT / "scripts/population"))
from setup import systems as described  # noqa: E402

from evoim.population import search  # noqa: E402
from evoim.population.sample import RANGES  # noqa: E402

SYSTEMS = {s.name: s for s in described()}
OTHERS, MULTIPLE = 0.01, 1.0
THREE = {"struct_uc_3": "#C2A5CF", "pop_test_struct_uc_20": "#8E5AA3", "struct_uc_100": "#40004B"}     # purple: k-out-of-n systems, light to dark by size
REFERENCE = "struct_uc_3"                              # the constant threshold is the one of this system at the benchmark prices
CHOSEN, STEP, LEVEL, AHEAD = "pop_test_owf_14", 4, 1, 6
WAIT, PRICE = "#7B848C", "#CBB191"                      # no action: a darker tone of NO_ACTION for lines; repair price: a light tone of REPAIR
rows = []

# ------------------------------------------------------------------------------------------ values of panel a
base = search.make_env(SYSTEMS[REFERENCE])
base.reset(1, "score", 0)
assets, _ = base.features()
PRICE_RATIO = float(assets["cost_repair"][0, 0] / assets["cost_failure"][0, 0])
low, high = (PRICE_RATIO / f for f in RANGES["failure_factor"][::-1])
ratio = np.geomspace(low, high, 101)
importance = {}
for name in THREE:
    s = SYSTEMS[name]
    env = search.make_env(s)
    env.reset(1, "score", 0)
    importance[name] = float(env._importance_at(np.full((1, s.n), OTHERS), 0)[0, 0])
    assert np.isclose(importance[name], comb(s.n - 1, s.n - s.k) * OTHERS ** (s.n - s.k) * (1 - OTHERS) ** (s.k - 1), rtol=1e-9)
threshold = {name: MULTIPLE * PRICE_RATIO / i for name, i in importance.items()}
for name, i in importance.items():
    rows += [dict(panel="a", system=name, n=SYSTEMS[name].n, k=SYSTEMS[name].k, quantity="repair threshold", x=x, value=MULTIPLE * x / i) for x in (*ratio, PRICE_RATIO)]
rows.append(dict(panel="a", quantity="constant threshold", value=threshold[REFERENCE]))

# ------------------------------------------------------------------------------------------ values of panels b and c
env = search.make_env(SYSTEMS[CHOSEN])


def start():
    env.reset(1, "score", 0)
    for _ in range(STEP):
        env.step(np.zeros((1, env.n), dtype=np.int64))
    return env.features()[0]


assets = start()
i = LEVEL                                              # components alternate between the two levels
F, price = float(assets["cost_failure"][0, i]), float(assets["cost_repair"][0, i])
W, G, V = (float(assets[f"{q}_{AHEAD}"][0, i]) for q in ("risk_wait", "repair_gain", "inspection_value"))
steps = np.arange(AHEAD + 1)
wait = np.array([0.0] + [float(env._wait(h)[0, i]) for h in steps[1:]])
after = wait - np.array([0.0] + [float(env._gain(h)[0, i]) for h in steps[1:]])
assert np.isclose(wait[-1], W) and np.isclose(wait[-1] - after[-1], G)

detect = float(env.beliefs.p_detect[0, i])
I1, Ih = F * float(env._derivative(1)[0, i]), F * float(env._derivative(AHEAD)[0, i])
new0, new = float(env._new(0)[i]), float(env._new(AHEAD - 2)[i])
net = {}
for outcome in (1, 0):                                 # the beliefs after each outcome, from the simulator itself
    start()
    action = np.zeros((1, env.n), dtype=np.int64)
    action[0, i] = 1
    env.step(action, outcomes=np.full((1, env.n), outcome, dtype=np.int8))
    p1 = float(env.beliefs.pf[0, i])
    for _ in range(AHEAD - 1):
        env.step(np.zeros((1, env.n), dtype=np.int64))
    net[outcome] = Ih * (float(env.beliefs.pf[0, i]) - new) - I1 * (p1 - new0) - price
chance = {1: detect, 0: 1 - detect}
known = sum(chance[o] * max(0.0, net[o]) for o in net)
unknown = max(0.0, sum(chance[o] * net[o] for o in net))
assert np.isclose(known - unknown, V, rtol=1e-6), (known - unknown, V)
where = dict(system=CHOSEN, n=SYSTEMS[CHOSEN].n)
rows += [dict(panel="b", **where, quantity=q, x=h, value=v) for q, series in (("added risk cost, no action", wait), ("added risk cost, repair now", after)) for h, v in zip(steps, series)]
rows += [dict(panel="b", **where, quantity=q, x=AHEAD, value=v) for q, v in (("risk of waiting W", W), ("gain of a repair G", G), ("repair price", price))]
rows += [dict(panel="c", **where, quantity=f"net gain of a repair, {name}", probability=chance[o], value=net[o]) for o, name in ((1, "detection"), (0, "no detection"))]
rows += [dict(panel="c", **where, quantity=q, value=v) for q, v in (("expected net gain, outcome known", known), ("expected net gain, outcome unknown", unknown), ("value of an inspection V", V))]

# ------------------------------------------------------------------------------------------ the figure
HEIGHT = 2.56
fig = plt.figure(figsize=(WIDTH, HEIGHT))
bottom, h = 0.340, 0.556
a, b, c = (fig.add_axes([x, bottom, w, h]) for x, w in ((0.083, 0.232), (0.402, 0.258), (0.744, 0.251)))
inch = 1 / (h * HEIGHT)
DASH = (0, (4, 2.5))


def title(ax, letter, text):
    ax.text(0, 1 + 0.07 * inch, f"({letter})", transform=ax.transAxes, fontsize=10, fontweight="bold", ha="left", va="bottom")
    ax.text(0.23 / (ax.get_position().width * WIDTH), 1 + 0.07 * inch, text, transform=ax.transAxes, fontsize=9, ha="left", va="bottom")


def distance(ax, x, y0, y1, label, side=1, color=BLACK):
    """Vertical dimension line with its symbol beside it."""
    ax.annotate("", (x, y1), (x, y0), arrowprops=dict(arrowstyle="<|-|>,head_length=0.28,head_width=0.13", lw=0.8, color=color, shrinkA=0, shrinkB=0, mutation_scale=10), annotation_clip=False)
    ax.annotate(label, (x, (y0 + y1) / 2), (3.5 * side, 0), textcoords="offset points", ha="left" if side > 0 else "right", va="center", fontsize=9, annotation_clip=False)


for name, color in THREE.items():
    y = MULTIPLE * ratio / importance[name]
    a.plot(ratio, y, color=color, lw=1.6, zorder=3)
    a.plot(PRICE_RATIO, threshold[name], "o", color=color, ms=4.6, mew=0, zorder=4)
    a.annotate(f"{threshold[name]:#.2g}", (PRICE_RATIO, threshold[name]), (4, -3), textcoords="offset points", ha="left", va="top", fontsize=8.5)
a.axhline(threshold[REFERENCE], color=BLACK, lw=1.0, ls=DASH, zorder=2)
a.set(xscale="log", yscale="log", xlim=(low, high), ylim=(0.002, 1), xlabel="Repair price / failure price", ylabel="Failure probability")
plain = FuncFormatter(lambda v, _: f"{v:g}")
a.xaxis.set_major_locator(FixedLocator([0.001, 0.002, 0.005])); a.xaxis.set_major_formatter(plain); a.xaxis.set_minor_locator(NullLocator())
a.yaxis.set_major_locator(FixedLocator([0.01, 0.1, 1])); a.yaxis.set_major_formatter(plain); a.yaxis.set_minor_locator(NullLocator())
title(a, "a", "Repair threshold")

b.plot(steps, wait, color=WAIT, lw=1.5, marker="o", ms=3.4, mew=0, clip_on=False, zorder=3)
b.plot(steps, after, color=REPAIR, lw=1.5, marker="s", ms=3.2, mew=0, clip_on=False, zorder=3)
b.set(xlim=(-0.2, 10.3), ylim=(0, 50), xticks=steps, xlabel="Steps ahead $h$", ylabel="Added risk cost")
b.xaxis.set_label_coords((AHEAD / 2 + 0.2) / 10.5, -0.27 * inch)
b.spines["bottom"].set_bounds(-0.2, 10.3)
for y, x1 in ((W, 8.0), (after[-1], 9.6)):
    b.plot([AHEAD, x1], [y, y], color=GUIDE, lw=0.7, zorder=1)
distance(b, 7.1, 0, W, "$W$", side=-1)
distance(b, 8.0, after[-1], W, "$G$")
b.bar(9.6, price, 0.55, bottom=after[-1], color=PRICE, lw=0, zorder=2)
title(b, "b", "Gain of a repair")

EDGE = 1 / 72 * 115 / (h * HEIGHT)                       # one point in units of the axis, which spans 115
c.bar([0, 1.1], [net[1], net[0]], 0.62, color=REPAIR, lw=0, zorder=2)
c.bar(2.5, known, 0.62, color=INSPECT, lw=0, zorder=2)
c.bar(3.85, unknown - EDGE / 2, 0.62 - 0.04, color="white", edgecolor=INSPECT, lw=1.0, zorder=2)     # the outer side of the edge is the value
c.axhline(0, color=BLACK, lw=0.6, zorder=3)
c.plot([2.81, 4.6], [known, known], color=GUIDE, lw=0.7, zorder=1); c.plot([4.16, 4.6], [unknown, unknown], color=GUIDE, lw=0.7, zorder=1)
distance(c, 4.55, unknown, known, "$V$")
c.set(xlim=(-0.5, 4.95), ylim=(-25, 90), yticks=[0, 40, 80], ylabel="Net gain of a repair")
c.set_xticks([0, 1.1, 2.5, 3.85], [f"Yes\n({100 * chance[1]:.0f}%)", f"No\n({100 * chance[0]:.0f}%)", "With\n", "Without\n"])
c.tick_params(axis="x", length=0, pad=2.5)
c.spines["bottom"].set_visible(False)
for x0, x1, text in ((-0.45, 1.55, ("Damage", "detected")), (2.05, 4.35, ("Inspection", ""))):
    c.plot([x0, x1], [-0.36 * inch] * 2, transform=c.get_xaxis_transform(), color=BLACK, lw=0.5, clip_on=False)
    for y, word in zip((-0.49, -0.62), text):
        c.text((x0 + x1) / 2, y * inch, word, transform=c.get_xaxis_transform(), ha="center", va="baseline", fontsize=8.5)
title(c, "c", "Value of an inspection")

line = lambda color, **k: Line2D([], [], color=color, **{"lw": 1.5, "mew": 0, **k})  # noqa: E731
first = [(line(color), f"$\\mathit{{k}}$ = {SYSTEMS[name].k}, $\\mathit{{n}}$ = {SYSTEMS[name].n}") for name, color in THREE.items()] + [(line(BLACK, lw=1.0, ls=DASH), "Constant threshold")]
second = [(line(WAIT, marker="o", ms=3.6), "No action"), (line(REPAIR, marker="s", ms=3.4), "Repair now"), (plt.Rectangle((0, 0), 1, 1, color=PRICE, lw=0), "Repair price")]
for entries, x in ((first, 0.178), (second, 0.537)):     # the entries of a panel stand under it, in one band
    handles, names = zip(*entries)
    fig.legend(handles, names, loc="upper center", bbox_to_anchor=(x, 0.38 / HEIGHT), ncol=2, borderpad=0, borderaxespad=0, fontsize=8.5,
               handlelength=1.4, handletextpad=0.45, columnspacing=1.0, labelspacing=0.3)
save(fig, "fig_quantities", rows)
print({n: round(t, 4) for n, t in threshold.items()}, "ratio", PRICE_RATIO, low, high)
print(f"{CHOSEN}: F={F:g} price={price:g} W={W:.2f} G={G:.2f} V={V:.2f} detect={detect:.3f} net={net} known={known:.2f} unknown={unknown:.2f} inspect={float(assets['cost_inspect'][0, i]):.3g}")
