"""What makes a rule portable, and how far does it carry? (a) Variants of the search; (b) systems outside the training ranges."""
from matplotlib.lines import Line2D
from w2style import *

inside, _ = unseen()
far, info = outside()
rows = []
fig = plt.figure(figsize=(WIDTH, 3.35))
a = fig.add_axes([0.08, 0.361, 0.405, 0.573])
b = fig.add_axes([0.575, 0.361, 0.415, 0.573])

OURS, OTHERS = dict(ms=5.2, mew=1.1, elinewidth=1.4, capsize=3.2, zorder=4), dict(ms=4.8, mew=0.9, elinewidth=1.0, capsize=2.5, zorder=3)
variants = [("Portable", "Decision\nquantities", 0.0), ("Raw Sonnet", "Beliefs,\nimportance,\nprices", 1.0), ("Cost Haiku", "Decision\nquantities", 2.35), ("No prices Haiku", "Beliefs,\nimportance", 3.35)]
for key, label, x in variants:
    v = inside[f"{key} mean"].to_numpy()
    mean, (low, high) = v.mean(), interval(v)
    seeds = [inside[f"{key} {s}"].mean() for s in (1, 2, 3)]
    a.errorbar(x, mean, yerr=[[mean - low], [high - mean]], fmt="o", color=PORTABLE, **OURS)
    a.plot([x + 0.18, x + 0.28, x + 0.38], seeds, "o", ms=3.6, mfc="white", mec=PORTABLE, mew=0.8, zorder=3)
    rows.append(dict(panel="a", rule=key, group="50 unseen systems", mean=mean, low=low, high=high, seed1=seeds[0], seed2=seeds[1], seed3=seeds[2]))
best = inside["R-cb+cap"].mean()
rows.append(dict(panel="a", rule="R-cb+cap", group="50 unseen systems", mean=best))
a.axhline(best, color=HAND, lw=1.0, ls=(0, (4, 2.5)), zorder=1)
a.set(xlim=(-0.5, 3.9), ylim=(1.0, 1.45), ylabel="Normalized cost")
a.set_xticks([x for *_, x in variants], [s for _, s, _ in variants])
for x, s in ((0.5, "Claude Sonnet 5.6"), (2.85, "Claude Haiku 5.5")):
    a.text(x, -0.293, s, transform=a.get_xaxis_transform(), ha="center", va="top", fontsize=8.5, fontstyle="italic")
    a.plot([x - 0.85, x + 0.85], [-0.278, -0.278], transform=a.get_xaxis_transform(), color=BLACK, lw=0.5, clip_on=False)

one, all_ = (info.subset != "far").to_numpy(), (info.subset == "far").to_numpy()
groups = [("Inside the\nranges (50)", inside, np.ones(50, bool)), ("One factor\noutside (40)", far, one), ("All factors\noutside (10)", far, all_)]
shown = [("Portable mean", PORTABLE, True), ("GP mean", GP, True), ("R-cb+cap", HAND, True), ("R-money", HAND, False)]
for g, (label, costs, m) in enumerate(groups):
    for j, (key, color, full) in enumerate(shown):
        v = costs[key].to_numpy()[m]
        mean, (low, high) = v.mean(), interval(v)
        b.errorbar(g + (j - 1.5) * 0.18, mean, yerr=[[mean - low], [high - mean]], fmt=MARKER[color], color=color, mfc=color if full else "white",
                   **OURS if color == PORTABLE else OTHERS)
        rows.append(dict(panel="b", rule=key, group=label.replace("\n", " "), mean=mean, low=low, high=high))
b.set(xlim=(-0.5, 2.5), ylim=(1.0, 2.0), ylabel="Normalized cost")
b.set_xticks(range(3), [g[0] for g in groups])
for ax in (a, b):
    ax.tick_params(axis="x", length=0)
panel(a, "a"); panel(b, "b")
line = lambda color, marker, full=True, **k: Line2D([], [], color=color, marker=marker, mew=0.9, mfc=color if full else "white", **{"lw": 0, "ms": 4.8, **k})  # noqa: E731
handles = [line(PORTABLE, "o", ms=5.4), Line2D([], [], color=PORTABLE, marker="o", ms=3.6, mew=0.8, mfc="white", lw=0), line(GP, "^"),
           line(HAND, "s", lw=1.0, ls=(0, (4, 2.5))), line(HAND, "s", False)]
names = ["Portable rule, mean of three seeds", "Portable rule, single seed", "Genetic programming", HAND_RULES["R-cb+cap"], HAND_RULES["R-money"]]
entries = list(zip(handles, names))
legend_below(fig, entries[:3], entries[3:], x=0.52, columnspacing=1.6, handlelength=2.6)
save(fig, "fig_portability", rows)
