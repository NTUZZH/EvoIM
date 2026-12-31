"""What if only inspection records exist? Cost of rules tuned or selected in a deterioration model estimated from records.

fig_records         one given rule form per system, tuned from observable records (actions, inspection outcomes, failures)
fig_records_states  selection among 36 fixed structures, records with logged damage states (Supplemental Materials, Section S5)
"""
import json
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
from scipy.stats import t as student
from w2style import *

RECORDS = ROOT / "results/dwm"
read = lambda name: [json.loads(line) for line in (RECORDS / name).open()]  # noqa: E731
pick = lambda row, arm, kind="rule": next(r for r in row["results"] if r["kind"] == kind and r["arm"] == arm)  # noqa: E731
mark = lambda full=True, **k: Line2D([], [], color=PORTABLE, mfc=PORTABLE if full else "white", **k)  # noqa: E731
SINGLE = dict(marker="o", ms=3.6, mew=0.7, alpha=0.5)
MEAN = dict(marker="D", ms=5.6, mew=1.0, lw=1.6)


def losses(study, reference, arm):
    """Cost above the mean of ten references in the true model (%), per system and number of records, checked against the summary table."""
    base, expert, loss = {}, {}, {}
    for row in read(reference):
        base.setdefault(row["setting"], []).append(pick(row, "true")["true_cost"])
        expert[row["setting"]] = pick(row, "true", "published expert")["true_cost"]
    assert all(len(v) == 10 for v in base.values())
    base = {s: np.mean(v) for s, v in base.items()}
    for row in read(f"{study}.jsonl"):
        if row["policy"] == "mixture":
            r, b = pick(row, arm), base[row["setting"]]
            loss.setdefault((row["setting"], row["histories"]), []).append((row["seed"], 100 * (r["deployed_cost"] / b - 1), 100 * (r["true_cost"] / b - 1)))
    table = pd.read_csv(RECORDS / f"{study}_summary.csv", dtype={"arm": str}).query("kind == 'rule' and arm == @arm and policy == 'mixture'").set_index(["setting", "histories"])
    for key, v in loss.items():
        v.sort()
        assert abs(np.mean([x[1] for x in v]) - table.loc[key, "loss_fitted_beliefs"]) < 1e-3 and abs(np.mean([x[2] for x in v]) - table.loc[key, "loss_true_beliefs"]) < 1e-3
    return loss, {s: 100 * (e / base[s] - 1) for s, e in expert.items()}


def draw(ax, loss, setting, seeds, rows, shift=1.0, side=1.13, full=True):
    """Mean over data sets as a line with diamonds, single data sets as dots beside it."""
    sizes, means = sorted(n for s, n in loss if s == setting), []
    for n in sizes:
        found, fitted, true = map(np.array, zip(*loss[setting, n]))
        assert list(found) == list(range(1, seeds + 1))
        half = student.ppf(0.975, seeds - 1) * fitted.std(ddof=1) / seeds ** 0.5
        means.append(fitted.mean())
        ax.plot(np.full(seeds, n * shift * side), fitted, ls="none", mfc=PORTABLE if full else "white", mec=PORTABLE, zorder=2, **SINGLE)
        rows.append(dict(setting=setting, records=n, mean=fitted.mean(), **{f"set{k}": x for k, x in zip(found, fitted)}, t_low=fitted.mean() - half, t_high=fitted.mean() + half,
                         mean_true_beliefs=true.mean()))
    ax.plot(np.array(sizes) * shift, means, color=PORTABLE, ls="-" if full else (0, (4, 2)), mfc=PORTABLE if full else "white", zorder=3, **MEAN)


def finish(axes, titles, ylabel, xlim, ticks):
    for ax, letter, title in zip(axes, "ab", titles):
        ax.axhline(0, color=BLACK, lw=0.6, zorder=1)
        ax.set_xscale("log")
        ax.set_yscale("symlog", linthresh=10, linscale=0.9)
        ax.set(xlim=xlim, ylim=(-6, 800), xlabel="Number of inspection records")
        ax.xaxis.set(major_locator=FixedLocator(ticks), major_formatter=FuncFormatter(lambda x, _: f"{x:,.0f}"), minor_locator=NullLocator())
        ax.yaxis.set(major_locator=FixedLocator([-5, 0, 5, 10, 20, 50, 100, 200, 500]), major_formatter=FuncFormatter(lambda x, _: f"{x:.0f}".replace("-", "\N{MINUS SIGN}")), minor_locator=NullLocator())
        panel(ax, letter, y=1.03)
        ax.text(0.085, 1.03, title, transform=ax.transAxes, fontsize=9, ha="left", va="bottom")
    axes[0].set_ylabel(ylabel)
    axes[1].set_yticklabels([])


# ---- main text: observable records, one given rule form, mean over five resampled models as the objective of the tuning (arm 0)
loss, expert = losses("one_structure_O", "one_structure_reference.jsonl", "0")
rows, fig = [], plt.figure(figsize=(WIDTH, 2.95))
axes = [fig.add_axes([0.115, 0.241, 0.41, 0.66]), fig.add_axes([0.575, 0.241, 0.41, 0.66])]
for ax, setting in zip(axes, ("owf_1", "struct_uc_5")):
    draw(ax, loss, setting, 3, rows, side=1.12)
    ax.axhline(expert[setting], color=EXPERT, lw=1.2, ls=(0, (5, 2.5)), zorder=1)
    rows.append(dict(setting=f"{setting}, expert heuristic", mean=expert[setting]))
finish(axes, ("One wind turbine", "5-component system"), "Additional cost (%)", (21, 1500), [30, 300, 1000])
legend_below(fig, [(mark(**MEAN), "Tuned rule, mean of three data sets"), (mark(lw=0, **SINGLE), "Tuned rule, single data set"),
                   (Line2D([], [], color=EXPERT, lw=1.2, ls=(0, (5, 2.5))), "Expert heuristic")], x=0.55, columnspacing=1.5, handlelength=2.4)
save(fig, "fig_records", rows)

# ---- supplement: records with damage states, selection among 36 structures in one model fitted to all records (arm single)
loss, _ = losses("fixed_rules_S", "fixed_reference.jsonl", "single")
rows, fig = [], plt.figure(figsize=(WIDTH, 3.1))
axes = [fig.add_axes([0.115, 0.287, 0.41, 0.62]), fig.add_axes([0.575, 0.287, 0.41, 0.62])]
draw(axes[0], loss, "owf_1", 5, rows)
draw(axes[1], loss, "struct_uc_5", 5, rows, shift=0.93)
draw(axes[1], loss, "struct_uc_10", 5, rows, shift=1.08, full=False)
finish(axes, ("One wind turbine", "$k$-out-of-$n$ systems"), "Cost above the same selection\nin the true model (%)", (22, 15000), [30, 100, 300, 1000, 3000, 10000])
fig.legend([mark(**MEAN), mark(lw=0, **SINGLE), mark(full=False, ls=(0, (4, 2)), **MEAN), mark(full=False, lw=0, **SINGLE)],
           ["Wind turbine or 5 components, mean of five data sets", "Wind turbine or 5 components, single data set", "10 components, mean of five data sets", "10 components, single data set"],
           loc="lower center", bbox_to_anchor=(0.53, 0.05 / 3.1), ncol=2, borderpad=0, borderaxespad=0, handletextpad=0.5, columnspacing=1.5, handlelength=2.6, labelspacing=0.35)
save(fig, "fig_records_states", rows)
