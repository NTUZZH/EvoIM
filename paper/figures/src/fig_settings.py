"""How do rules found for single systems compare with the expert heuristic and with published learned policies, by type and size of system?

Usage: fig_settings.py [settings.csv]     (default results/main/settings.csv)
Everything is divided by the cost of the expert heuristic in the same setting. A series without a value in a setting is not drawn there.
The printed portable rule (results/population/benchmark_all.csv) was simulated on the scoring episodes, on which results/main/settings.csv
has the cost of the expert heuristic. With settings_final.csv (test stream), the portable rule is therefore divided by the cost of the expert
heuristic on the scoring episodes (score_expert_cost of summary_final.csv beside it).
"""
import re
import sys

from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
from w2style import *

SOURCE = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results/main/settings.csv"

KN = "$\\mathit{k}$-out-of-$\\mathit{n}$ systems"
TICKS = [0.25, 0.3, 0.4, 0.5, 0.6, 0.8, 1, 1.5, 2, 3, 4, 6, 8]
# road networks: number of segments; budget in millions for a period of five steps (facts of the benchmark, from the task cards)
ROADS = {"ToyExample": (12, "6.5"), "Cologne": (60, "200"), "CologneBonnDusseldorf": (178, "800")}
BUDGETS = {"critical-budget": "150", "": None, "moderate-budget": "300", "unconstrained": "∞"}


def place(name):
    """(panel, block, order in the block, tick label) of a setting."""
    if m := re.fullmatch(r"struct_(uc|c)_(\d+)(_cc)?", name):
        return "b" if m[3] else "a", ("uc", "c").index(m[1]), int(m[2]), m[2]
    if m := re.fullmatch(r"owf_(\d+)(_cc|_per_level)?", name):
        return "c", (None, "_cc", "_per_level").index(m[2]), int(m[1]), m[1]
    if m := re.fullmatch(r"(ToyExample|Cologne|CologneBonnDusseldorf)-v\d+(?:-(.+))?", name):
        return "d", list(ROADS).index(m[1]), list(BUDGETS).index(m[2] or ""), BUDGETS[m[2] or ""] or ROADS[m[1]][1]
    raise ValueError(f"unknown setting {name}")


PANELS = {"a": (f"{KN}, no campaign price", ["Independent deterioration", "Correlated deterioration"], "Number of components"),
          "b": (f"{KN}, with campaign price", ["Independent deterioration", "Correlated deterioration"], "Number of components"),
          "c": ("Offshore wind farms", ["No campaign price", "Campaign price", "Per-level accounting"], "Number of turbines"),
          "d": ("Road networks", [f"{n}\nsegments" for n, _ in ROADS.values()], "Budget per period (millions)")}

d = pd.read_csv(SOURCE)
d[["panel", "block", "order", "label"]] = [place(s) for s in d.setting]
d = d.sort_values(["panel", "block", "order"]).reset_index(drop=True)
unchanged = pd.read_csv(ROOT / "results/population/benchmark_all.csv").query("rule == 'printed'").set_index("setting").cost
assert set(unchanged.index) <= set(d.setting)
d["portable"] = d.setting.map(unchanged)
columns = {"rule": "median", "rule_lowest": "lowest", "rule_highest": "highest", "learned_best": "learned_best", "learned_median": "learned_median",
           "portable": "portable", "reference": "reference_cost"}
for new, old in columns.items():
    d[f"rel_{new}"] = pd.to_numeric(d[old], errors="coerce") / d.expert
if SOURCE.stem == "settings_final":  # the portable rule and its expert heuristic on the same episodes
    searches = pd.read_csv(SOURCE.with_name("summary_final.csv"))
    d["rel_portable"] = d.portable / d.setting.map(searches.groupby("setting").score_expert_cost.first())
# one slot per setting, a gap between blocks; a block with four series needs more width and one without learned policies less
GAP, NARROW, WIDE = 0.7, 0.85, 1.25
d["x"], span = 0.0, {}
for p, g in d.groupby("panel"):
    x = 0.0
    for _, k in g.groupby("block"):
        pitch = NARROW if k.rel_learned_best.isna().all() else WIDE if k.rel_portable.notna().any() else 1
        d.loc[k.index, "x"] = x + pitch * np.arange(len(k))
        x += pitch * (len(k) - 1) + 1 + GAP
    span[p] = x - GAP + 0.1
values = d[[f"rel_{c}" for c in columns]].to_numpy()
LIMITS = (np.nanmin(values) / 1.13, max(np.nanmax(values), 1) * 1.1)

LEFT, RIGHT, BETWEEN = 0.09, 0.995, 0.045
height, h = 5.3, 0.285
fig = plt.figure(figsize=(WIDTH, height))
OFFSET = {"rule": -0.25, "learned_best": 0.03, "learned_median": 0.28}
FOUR = {"rule": -0.37, "portable": -0.10, "learned_best": 0.17, "learned_median": 0.42}  # blocks with the portable rule and learned policies
TWO = {"rule": -0.20, "portable": 0.12}  # blocks without learned policies
DYNAMIC = (0, (1, 0.8))
for s in ("rule", "portable", "learned_best", "learned_median"):
    learned, portable = d.groupby(["panel", "block"]).rel_learned_best.transform("count") > 0, d.rel_portable.notna()
    d[f"x_{s}"] = d.x + np.select([learned & portable, portable], [FOUR[s], TWO.get(s, 0)], OFFSET.get(s, 0))
for row, top in (("ab", 0.953), ("cd", 0.512)):
    row = [p for p in row if p in span]
    unit = (RIGHT - LEFT - BETWEEN * (len(row) - 1)) / sum(span[p] for p in row)
    left = LEFT
    for p in row:
        g, (title, blocks, xlabel) = d[d.panel == p], PANELS[p]
        ax = fig.add_axes([left, top - h, unit * span[p], h])
        left += unit * span[p] + BETWEEN
        ax.set_yscale("log")
        ax.set(xlim=(-0.55, span[p] - 0.55), ylim=LIMITS)
        ax.yaxis.set_major_locator(FixedLocator([t for t in TICKS if LIMITS[0] <= t <= LIMITS[1]]))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.axhline(1, color=EXPERT, lw=1.0, ls=(0, (4, 2.5)), zorder=1)
        for kind, dash in (("exact optimum", "-"), ("dynamic program", DYNAMIC)):
            k = g[g.reference_kind == kind]
            ax.hlines(k.rel_reference, k.x - 0.38, k.x + 0.30, color=BLACK, lw=1.3, ls=dash, zorder=2)
        ax.errorbar(g.x_rule, g.rel_rule, yerr=[g.rel_rule - g.rel_rule_lowest, g.rel_rule_highest - g.rel_rule], fmt="none", ecolor=PORTABLE,
                    elinewidth=1.3, capsize=2.1, capthick=1.1, zorder=6)
        ax.plot(g.x_rule, g.rel_rule, "D", ms=4.8, mew=0, color=PORTABLE, zorder=7)
        ax.plot(g.x_learned_best, g.rel_learned_best, "v", ms=4.8, mew=0, color=LEARNED, zorder=4)
        ax.plot(g.x_learned_median, g.rel_learned_median, "v", ms=4.3, mew=0.8, mfc="white", mec=LEARNED, zorder=4)
        ax.plot(g.x_portable, g.rel_portable, "o", ms=4.4, mew=1.0, mfc="white", mec=PORTABLE, zorder=5)
        ax.set_xticks(g.x, g.label)
        ax.tick_params(axis="x", length=0, pad=2.5)
        inch = 1 / (h * height)  # one inch in axes units
        for b, k in g.groupby("block"):
            ax.plot([k.x.min() - 0.42, k.x.max() + 0.42], [-0.215 * inch] * 2, transform=ax.get_xaxis_transform(), color=BLACK, lw=0.5, clip_on=False)
            ax.text(k.x.mean(), -0.335 * inch, blocks[b].split("\n")[0], transform=ax.get_xaxis_transform(), ha="center", va="baseline", fontsize=8.5)
            if "\n" in blocks[b]:
                ax.text(k.x.mean(), -0.455 * inch, blocks[b].split("\n")[1], transform=ax.get_xaxis_transform(), ha="center", va="baseline", fontsize=8.5)
        ax.text(0.5, -(0.62 if p in "cd" else 0.51) * inch, xlabel, transform=ax.transAxes, ha="center", va="baseline", fontsize=9)
        ax.text(0, 1 + 0.07 * inch, f"({p})", transform=ax.transAxes, fontsize=10, fontweight="bold", ha="left", va="bottom")
        ax.text(0.25 / (unit * span[p] * WIDTH), 1 + 0.07 * inch, title, transform=ax.transAxes, fontsize=9, ha="left", va="bottom")
        if p == row[0]:
            ax.set_ylabel("Cost relative to expert heuristic")
            ax.yaxis.set_label_coords(-0.40 / (unit * span[p] * WIDTH), 0.5)
        else:
            ax.tick_params(axis="y", labelleft=False)

mark = lambda color, marker, ms, **k: Line2D([], [], color=color, marker=marker, ms=ms, lw=0, **{"mew": 0, **k})  # noqa: E731
line = lambda color, ls, lw: Line2D([], [], color=color, ls=ls, lw=lw)  # noqa: E731
entries = {"Rule found for the setting": mark(PORTABLE, "D", 5.0), "Portable rule, unchanged": mark(PORTABLE, "o", 4.6, mew=1.0, mfc="white"),
           "Expert heuristic": line(EXPERT, (0, (4, 2.5)), 1.0), "Best published learned policy": mark(LEARNED, "v", 5.2),
           "Median of published learned policies": mark(LEARNED, "v", 4.7, mew=0.8, mfc="white"), "Exact optimum": line(BLACK, "-", 1.3),
           "Dynamic programming": line(BLACK, DYNAMIC, 1.3)}
entries = [(handle, name) for name, handle in entries.items()]
legend_below(fig, entries[:4], entries[4:], x=0.5, columnspacing=1.0, handletextpad=0.4, handlelength=1.3)

data = d[["panel", "setting", "searches", *[f"rel_{c}" for c in columns], "reference_kind"]]
save(fig, "fig_settings", data.rename(columns=lambda c: c.replace("rel_", "")))
