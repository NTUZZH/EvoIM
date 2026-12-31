"""Does EvoIM-12B propose better rules than its base model, and does this lower the cost of a search?

(a) Share of proposals with a large gain, with 95% intervals from the resampling of the proposal test; (b) cost of the best rule against the number of
calls, median and quartiles of the held-out settings; (c) change of the cost after 100 calls in every held-out setting.
"""
import sys

from matplotlib.lines import Line2D
from w2style import *

sys.path.insert(0, str(ROOT / "scripts/finetune"))
from paper_numbers import BASE as BASE_MODEL, BUDGET, GROUPS, OURS, load  # noqa: E402

BLUE = HAND                                                # the base model takes the blue of the palette in this figure
STYLE = {BASE_MODEL: dict(color=BLUE, marker="s", ms=4.8, elinewidth=1.0, mew=0.9, zorder=3), OURS: dict(color=PORTABLE, marker="o", ms=5.6, elinewidth=1.4, mew=1.2, zorder=4)}
NAMES = {"structures": "$\\mathit{k}$-out-\nof-$\\mathit{n}$", "farms": "Wind\nfarm", "roads": "Road\nnetwork", "all": "All"}

d = load()
rows = []
fig = plt.figure(figsize=(WIDTH, 2.75))
bottom, height = 0.262, 0.63
a, b, c = (fig.add_axes([x, bottom, w, height]) for x, w in ((0.072, 0.25), (0.408, 0.222), (0.716, 0.278)))

places = dict(zip([*GROUPS, "all"], (0, 1, 2, 3.15)))
for g, i in places.items():
    v = d["proposals"]["groups"][g]
    for name, shift in ((BASE_MODEL, -0.17), (OURS, 0.17)):
        y, (low, high) = 100 * v["large"][name], (100 * x for x in v["limits"][name])
        s = STYLE[name]
        a.errorbar(i + shift, y, yerr=[[y - low], [high - y]], fmt=s["marker"], color=s["color"], ms=s["ms"], mew=s["mew"], mec=s["color"], elinewidth=s["elinewidth"], capsize=2.5, zorder=s["zorder"])
        rows.append(dict(panel="a", series=name, group=g, value=y, low=low, high=high, settings=v["settings"]))
a.set(xlim=(-0.55, 3.7), ylim=(0, 45), ylabel="Proposals with a large gain (%)", yticks=range(0, 41, 10))
a.set_xticks(list(places.values()), [NAMES[g] for g in places])
a.tick_params(axis="x", length=0)

x = np.arange(BUDGET + 1)                                  # 0: the tuned initial rules, equal for both models
for name in (BASE_MODEL, OURS):
    curves = np.array([r["curve"][name] for r in d["searches"]["settings"].values()])
    low, mid, high = np.quantile(curves, (0.25, 0.5, 0.75), axis=0)
    color, z = STYLE[name]["color"], STYLE[name]["zorder"]
    b.fill_between(x, low, high, step="post", color=color, alpha=0.15, lw=0, zorder=z - 2)
    b.step(x, mid, where="post", color=color, lw=1.8 if name == OURS else 1.4, ls="-" if name == OURS else (0, (4, 1.5)), zorder=z)
    rows += [dict(panel="b", series=name, call=k, value=m, low=lo, high=hi) for k, m, lo, hi in zip(x, mid, low, high)]
b.axhline(1, color=BLUE, lw=0.8, ls=(0, (1.5, 1.5)), zorder=1)
b.axhline(1.02, color="#666666", lw=0.8, ls=(0, (5, 2, 1, 2)), zorder=1)             # the target of the calls in the text
b.set(xlim=(0, 100), xlabel="Model calls", ylabel="Relative cost", xticks=[0, 25, 50, 75, 100])

y = 0.0
centers = []
for g in GROUPS:
    part = sorted(((r["change_100"], s) for s, r in d["searches"]["settings"].items() if r["group"] == g))
    xs = y + np.arange(len(part))
    c.vlines(xs, 0, [v for v, _ in part], color=PORTABLE, lw=1.0, zorder=3)
    c.plot(xs, [v for v, _ in part], "o", color=PORTABLE, ms=4.6, mew=0, zorder=4)
    rows += [dict(panel="c", series=OURS, group=g, setting=s, value=v) for v, s in part]
    centers.append(xs.mean())
    y = xs[-1] + 2.2
c.axhline(0, color=BLACK, lw=0.6, zorder=2)
c.set(xlim=(-0.9, y - 1.3), ylim=(-55, 15), ylabel="Change in lowest cost (%)", yticks=range(-50, 11, 10))
c.set_xticks(centers, [NAMES[g] for g in GROUPS])
c.tick_params(axis="x", length=0)

for ax, letter, title in ((a, "a", "Proposals"), (b, "b", "Search progress"), (c, "c", f"Cost after {BUDGET} calls")):
    ax.set_title(f"({letter}) {title}", loc="left", fontsize=9.5, fontweight="bold", pad=6)
handle = lambda n: Line2D([], [], color=STYLE[n]["color"], marker=STYLE[n]["marker"], ms=STYLE[n]["ms"], mew=0, lw=1.8 if n == OURS else 1.4, ls="-" if n == OURS else (0, (4, 1.5)))  # noqa: E731
legend_below(fig, [(handle(OURS), OURS), (handle(BASE_MODEL), BASE_MODEL), (Line2D([], [], color=BLUE, lw=0.8, ls=(0, (1.5, 1.5))), f"{BASE_MODEL} after 400 calls"),
                   (Line2D([], [], color="#666666", lw=0.8, ls=(0, (5, 2, 1, 2))), "Target, 2% above")], handlelength=2.4, columnspacing=1.5)
save(fig, "fig_model", rows)
