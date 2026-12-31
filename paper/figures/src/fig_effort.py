"""How much search does a portable rule need? Lowest population cost against the number of structures proposed."""
from w2style import *

d = pd.read_csv(DATA / "curves.csv")
check = pd.read_csv(DATA / "anytime.csv")
rows = []
fig = plt.figure(figsize=(WIDTH, 2.75))
ax = fig.add_axes([0.095, 0.261, 0.89, 0.716])
for arm, label, color, dash in (("genetic programming, full grammar", "Genetic programming", GP, "-"), ("cost units, Gemma 4 12B", "EvoIM, Gemma 4 12B", PORTABLE, (0, (1, 1.1))),
                                ("cost units, Haiku", "EvoIM, Claude Haiku 5.5", PORTABLE, (0, (4, 2))),
                                ("cost units, Sonnet", "EvoIM, Claude Sonnet 5.6", PORTABLE, "-")):
    t = d[d.arm == arm].pivot(index="call", columns="seed", values="objective")
    assert t.shape[1] == 3 and not t.isna().any().any()
    x, low, mid, high = t.index.to_numpy(), t.min(axis=1), t.median(axis=1), t.max(axis=1)
    ax.fill_between(x, low, high, step="post", color=color, alpha=0.16, lw=0)
    ax.step(x, mid, where="post", color=color, lw=1.8 if color == PORTABLE else 1.4, ls=dash, solid_capstyle="butt", label=label)
    rows += [dict(method=label, structures=i, seed1=t.loc[i, 1], seed2=t.loc[i, 2], seed3=t.loc[i, 3], median=mid[i], low=low[i], high=high[i]) for i in x]
for run, g in check.groupby("run"):  # the two source files agree
    kind = {"full": "cost units, Sonnet", "gpfull": "genetic programming, full grammar", "gp": "genetic programming"}[run.split("__")[2]]
    h = d[(d.arm == kind) & (d.seed == int(run[-1]))]
    assert np.array_equal(g.objective.to_numpy(), h.objective.to_numpy())
ax.set(xlim=(0, 300), ylim=(1.03, 1.13), xlabel="Structures proposed", ylabel="Lowest population cost")
legend_below(fig, list(zip(*ax.get_legend_handles_labels()))[::-1], x=0.505, handlelength=2.0, handletextpad=0.4, columnspacing=1.2, fontsize=8.5)
save(fig, "fig_effort", rows)
