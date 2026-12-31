"""Shared style and data access for the figures and tables of the paper.

One color, one meaning, in every figure:
  PORTABLE    strong red: rules found by EvoIM (the portable rule, the variants of its search, rules found or tuned for one system);
              nothing else is red, and these series are drawn last, a little heavier, and named first in the legend
  HAND        hand-written rules with constants tuned on the training systems
  GP          genetic programming
  LEARNED     learned policies
  EXPERT      expert heuristics published with the benchmarks
  INSPECT, REPAIR, NO_ACTION  the three actions of a policy, wherever a figure shows single decisions
The marker repeats the meaning of the color, so that the figures also work in greyscale; a rule found or tuned for one system is a diamond.
Every figure has one legend, centered under its panels.
"""
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "results/population"
FIGURES = ROOT / "paper/figures"
TABLES = ROOT / "paper/tables"

PORTABLE, HAND, GP, LEARNED, EXPERT = "#E41A1C", "#2166AC", "#E08214", "#1B7837", "#666666"
MARKER = {PORTABLE: "o", HAND: "s", GP: "^", LEARNED: "v", EXPERT: "X"}
INSPECT, REPAIR, NO_ACTION = "#1A9CB0", "#8C510A", "#C3C8CD"
BLACK, GUIDE = "#000000", "#BDBDBD"
WIDTH = 6.32  # inches: text width of 6.5 in minus the frame around a figure, so that type prints at its nominal size

for path in sorted((FIGURES / "fonts").glob("TeXGyreTermes-*.ttf")):
    font_manager.fontManager.addfont(path)
FACE = "TeX Gyre Termes"
mpl.rcParams.update({
    "font.family": FACE, "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 9,
    "mathtext.fontset": "custom", "mathtext.rm": FACE, "mathtext.it": f"{FACE}:italic", "mathtext.bf": f"{FACE}:bold", "mathtext.bfit": f"{FACE}:italic:bold", "mathtext.cal": FACE, "mathtext.sf": FACE, "mathtext.tt": FACE,
    "mathtext.fallback": "stix", "axes.unicode_minus": True,
    "text.color": BLACK, "axes.labelcolor": BLACK, "xtick.color": BLACK, "ytick.color": BLACK, "axes.edgecolor": BLACK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.direction": "out", "ytick.direction": "out", "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "legend.frameon": False, "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.dpi": 300,
})


def save(fig, name, data):
    """Vector PDF and 300 dpi PNG at the exact figure size, with the plotted values beside them."""
    fig.savefig(FIGURES / f"{name}.pdf", metadata={"Creator": None, "Producer": None, "CreationDate": None})
    fig.savefig(FIGURES / f"{name}.png", dpi=300, metadata={"Software": None})
    pd.DataFrame(data).to_csv(FIGURES / f"{name}_data.csv", index=False, float_format="%.6g")
    plt.close(fig)


def panel(ax, letter, x=0.0, y=1.02):
    """Panel letter in parentheses, "(a)", above the left end of the axis."""
    ax.text(x, y, f"({letter})", transform=ax.transAxes, fontsize=10, fontweight="bold", ha="left", va="bottom")


def legend_below(fig, *lines, x=0.5, y=0.05, **options):
    """Legend under the panels: every line is a list of (handle, name), centered at x; y is the lower edge in inches."""
    for i, line in enumerate(reversed(lines)):
        handles, names = zip(*line)
        fig.legend(handles, names, loc="lower center", bbox_to_anchor=(x, (y + 0.175 * i) / fig.get_figheight()), ncol=len(line), borderpad=0, borderaxespad=0,
                   **{"handletextpad": 0.5, "columnspacing": 1.8, **options})


def interval(values, statistic=None, draws=10_000):
    """95% bootstrap interval over systems, with the generator and seed of the result tables."""
    values = [np.asarray(v) for v in values] if isinstance(values, (list, tuple)) else [np.asarray(values)]
    statistic = statistic or (lambda m: m)
    index = np.random.default_rng(1).integers(0, values[0].size, (draws, values[0].size))
    return tuple(np.quantile(statistic(*(v[index].mean(1) for v in values)), (0.025, 0.975)))


# ---- normalized cost per system: columns are rules, rows are systems
HAND_RULES = {"R-cb+cap": "Cost-benefit rule, limited inspections", "R-cb": "Cost-benefit rule", "R-cb+risk": "Cost-benefit rule, shared risk",
              "R-money": "Risk-threshold rule", "R-raw": "Belief-threshold rule"}
ARMS = {"cost units, Sonnet": "Portable", "genetic programming, full grammar": "GP", "raw fields, Sonnet": "Raw Sonnet",
        "cost units, Haiku": "Cost Haiku", "no prices, Haiku": "No prices Haiku", "cost units, Gemma 4 12B": "Cost Gemma"}


def unseen():
    """The 50 unseen systems: (costs, systems)."""
    d = pd.read_csv(DATA / "per_system.csv")
    d = d[d.variant.isin(["best", "population constants"])]
    d = d[d.arm.isin([*ARMS, *HAND_RULES])]
    d["rule"] = [a if a in HAND_RULES else f"{ARMS[a]} {int(s)}" for a, s in zip(d.arm, d.seed)]
    systems = d.drop_duplicates("system").set_index("system")[["family", "stratum", "n"]]
    costs = d.pivot(index="system", columns="rule", values="normalized").loc[systems.index]
    assert costs.shape[0] == 50 and not costs.isna().any().any()
    return add_means(costs, ARMS.values()), systems


def outside():
    """The 50 unseen systems outside the training ranges: (costs, systems)."""
    d = pd.read_csv(DATA / "far.csv")
    names = {f"{old} {s}": f"{new} {s}" for old, new in (("cost Sonnet", "Portable"), ("cost GP", "GP")) for s in (1, 2, 3)}
    d = d[d.rule.isin([*names, *HAND_RULES])].copy()
    d["rule"] = d.rule.replace(names)
    systems = d.drop_duplicates("system").set_index("system")[["family", "subset", "n"]]
    costs = d.pivot(index="system", columns="rule", values="normalized").loc[systems.index]
    assert costs.shape[0] == 50 and not costs.isna().any().any()
    return add_means(costs, ("Portable", "GP")), systems


def add_means(costs, arms):
    costs = costs.copy()
    for arm in arms:
        costs[f"{arm} mean"] = costs[[f"{arm} {s}" for s in (1, 2, 3)]].mean(axis=1)
    return costs
