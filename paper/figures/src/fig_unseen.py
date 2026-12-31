"""Does one portable rule serve unseen systems? (a) Level of every rule; (b) systems by type and size class."""
from matplotlib.lines import Line2D
from w2style import *

costs, systems = unseen()
d = pd.read_csv(DATA / "per_system.csv")                   # the printed rule: seed 3, pruned
costs["Printed"] = d[(d.arm == "cost units, Sonnet") & (d.seed == 3) & (d.variant == "pruned")].set_index("system").normalized.loc[costs.index]
assert round(costs["Printed"].mean(), 3) == 1.090
rules = ([(f"Portable {s}", f"Portable rule, seed {s}", PORTABLE) for s in (1, 2, 3)] + [("Printed", "Printed rule (seed 3, pruned)", PORTABLE)]
         + [(f"GP {s}", f"Genetic programming, seed {s}", GP) for s in (1, 2, 3)]
         + [(k, HAND_RULES[k], HAND) for k in ("R-cb+cap", "R-cb", "R-cb+risk", "R-money", "R-raw")])
LIMIT = 1.42
rows = []
fig = plt.figure(figsize=(WIDTH, 3.75))
bottom, height = 0.192, 0.745
a = fig.add_axes([0.335, bottom, 0.265, height])
b = fig.add_axes([0.705, bottom, 0.285, height])

y = 0.0
ticks = []
for i, (key, label, color) in enumerate(rules):
    y += 0.55 if i and color != rules[i - 1][2] else 0
    v = costs[key].to_numpy()
    mean, (low, high) = v.mean(), interval(v)
    rows.append(dict(panel="a", rule=label, group="all 50 systems", mean=mean, low=low, high=high))
    if low < LIMIT:
        a.errorbar(mean, y, xerr=[[mean - low], [high - mean]], fmt=MARKER[color], color=color, capsize=2.5,
                   **dict(ms=5.4, mew=1.2, elinewidth=1.4, zorder=4) if color == PORTABLE else dict(ms=4.5, mew=0.9, elinewidth=1.0))
    else:  # beyond the axis: the value cannot be read otherwise
        a.plot(LIMIT, y, marker=">", ms=4.5, mew=0, color=color, clip_on=False)
        a.text(LIMIT - 0.02, y, f"{mean:.2f} [{low:.2f}, {high:.2f}]", ha="right", va="center", fontsize=8.5)
    ticks.append((y, label))
    y += 1
a.set(xlim=(1.0, LIMIT), ylim=(y - 0.4, -0.6), xlabel="Normalized cost", xticks=[1.0, 1.1, 1.2, 1.3, 1.4])
a.set_yticks([t for t, _ in ticks], [s for _, s in ticks])
a.tick_params(axis="y", length=0)

shown = [("Portable mean", "Portable rule", PORTABLE), ("GP mean", "Genetic programming", GP), ("R-cb+cap", "Hand-written rules", HAND)]
y, ticks = 0.0, []
for family, name in (("struct_uc", r"$\mathbfit{k}$-out-of-$\mathbfit{n}$"), ("owf", "Wind farm")):
    b.text(-0.027, y, name, transform=b.get_yaxis_transform(), ha="right", va="center", fontsize=8.5, fontweight="bold")
    y += 1.35
    for stratum in ("small", "medium", "large"):
        m = ((systems.family == family) & (systems.stratum == stratum)).to_numpy()
        ticks.append((y + 1, stratum.capitalize()))
        for key, label, color in shown:
            v = costs[key].to_numpy()[m]
            mean, (low, high) = v.mean(), interval(v)
            b.plot(v, np.full(v.size, y), "o", ms=2.9, mew=0, color=color, alpha=0.32, zorder=1)
            b.plot(mean, y, marker=MARKER[color], ms=6 if color == PORTABLE else 5, mew=0.5, mec="white", color=color, zorder=4 if color == PORTABLE else 3)
            rows.append(dict(panel="b", rule=label, group=f"{family} {stratum}", mean=mean, low=low, high=high, systems=m.sum()))
            rows += [dict(panel="b", rule=label, group=f"{family} {stratum}", system=s, mean=x) for s, x in zip(costs.index[m], v)]
            y += 1
        y += 0.9
    y += 0.35
b.set(xlim=(0.9, 1.52), ylim=(y - 1.65, -0.6), xlabel="Normalized cost", xticks=[1.0, 1.2, 1.4])
b.set_yticks([t for t, _ in ticks], [s for _, s in ticks])
b.tick_params(axis="y", length=0)
panel(a, "a"); panel(b, "b")
legend_below(fig, [(Line2D([], [], color=c, marker=MARKER[c], ms=6 if c == PORTABLE else 5, mew=0, lw=0), s) for _, s, c in shown], handletextpad=0.3, columnspacing=2.2)
save(fig, "fig_unseen", rows)
