"""Compares every plotted or tabulated value with the result tables that were written by scripts/population."""
import re

from w2style import *

arms = pd.read_csv(DATA / "arms.csv")
printed = arms[(arms.arm == "cost units, Sonnet") & (arms.seed == 3) & (arms.variant == "pruned")]
arms = arms[arms.variant.isin(["best", "population constants"])]
names = {**{f"{v} {s}": (k, s) for k, v in ARMS.items() for s in (1, 2, 3)}, **{k: (k, None) for k in HAND_RULES}}
count = worst = 0


def same(a, b, tolerance, what):
    global count
    count += 1
    assert abs(a - b) <= tolerance, (what, a, b)


def row(key):
    if key == "Printed":
        assert len(printed) == 1
        return printed.iloc[0]
    arm, seed = names[key]
    r = arms[(arms.arm == arm) & (arms.seed.isna() if seed is None else arms.seed == seed)]
    assert len(r) == 1
    return r.iloc[0]


def markdown(name, label, column):
    """Cell of the first row of a Markdown table whose first cells equal `label`."""
    for line in (DATA / name).read_text().splitlines():
        cells = [c.strip() for c in line.strip("|").split("|")]
        if cells[:len(label)] == list(label):
            return [float(x) for x in re.findall(r"-?\d+\.\d+|-?\d+", cells[column])]
    raise KeyError(label)


t = pd.read_csv(TABLES / "tables_data.csv")
for r in t[t.table == "unseen"].itertuples():
    if r.rule in names:
        a = row(r.rule)
        for x, y in ((r.All, "normalized"), (r.low, "normalized_low"), (r.high, "normalized_high"), (r.kofn, "normalized k-out-of-n"), (r.farm, "normalized wind farm")):
            same(x, a[y], 2e-5, (r.rule, y))
for i, g in enumerate(("All", "kofn", "farm", "small", "medium", "large")):
    label = {"All": "all", "kofn": "k-out-of-n", "farm": "wind farm"}.get(g, g)
    same(t[(t.table == "unseen") & (t.rule == "Portable mean")][g].iloc[0], markdown("tables_extra.md", ("cost units, Sonnet (3)", label), 3)[0], 6e-4, g)

u = pd.read_csv(FIGURES / "fig_unseen_data.csv")
label = {f"Portable rule, seed {s}": f"Portable {s}" for s in (1, 2, 3)} | {f"Genetic programming, seed {s}": f"GP {s}" for s in (1, 2, 3)} | {v: k for k, v in HAND_RULES.items()} | {"Printed rule (seed 3, pruned)": "Printed"}
for r in u[u.panel == "a"].itertuples():
    for x, y in ((r.mean, "normalized"), (r.low, "normalized_low"), (r.high, "normalized_high")):
        same(x, row(label[r.rule])[y], 2e-5, r.rule)
arm = {"Portable rule": "Portable", "Genetic programming": "GP"}
for r in u[(u.panel == "b") & u.system.isna()].itertuples() if u.system.dtype == object else u[(u.panel == "b") & u.low.notna()].itertuples():
    if pd.isna(r.low):
        continue
    column = "normalized " + r.group.replace("struct_uc", "k-out-of-n").replace("owf", "wind farm")
    keys = [f"{arm[r.rule]} {s}" for s in (1, 2, 3)] if r.rule in arm else ["R-cb+cap"]
    same(r.mean, np.mean([row(k)[column] for k in keys]), 2e-5, (r.rule, column))

p = pd.read_csv(FIGURES / "fig_portability_data.csv")
for r in p[p.panel == "a"].itertuples():
    if r.rule != "R-cb+cap":
        for s in (1, 2, 3):
            same(getattr(r, f"seed{s}"), row(f"{r.rule} {s}").normalized, 2e-5, r.rule)
far = {"Portable mean": "mean of cost Sonnet (3)", "GP mean": "mean of cost GP (3)", "R-cb+cap": "R-cb+cap", "R-money": "R-money"}
for r in p[(p.panel == "b") & ~p.group.str.startswith("Inside")].itertuples():
    same(r.mean, markdown("tables_studies.md", (far[r.rule],), 2 if r.group.startswith("One") else 3)[0], 6e-4, (r.rule, r.group))

report = {"portable": (11.8, 18.9, 12.2, 4.1, 12.1), "tuned": (3.0, 6.8, 3.2, 0.8, 1.3), "cb": (4.6, 6.1, 6.7, 3.3, 2.3)}
for r in t[t.table == "price"].itertuples():
    for x, y in zip((r.All, r.ksmall, r.klarge, r.wsmall, r.wlarge), report.get(r.rule, ())):
        same(x, y, 0.051, r.rule)
    if r.rule == "fixed":
        same(r.All, 1.1, 0.051, r.rule)

costs, info = outside()
for name, m in (("all 50", np.ones(50, bool)), ("one factor", info.subset != "far"), ("all factors", info.subset == "far")):
    for ref in ("R-cb", "R-cb+cap"):
        x, y = costs["Portable mean"].to_numpy()[np.asarray(m)], costs[ref].to_numpy()[np.asarray(m)]
        print(f"outside the ranges, {name}, saving against {ref}: {100 * (1 - x.mean() / y.mean()):.1f}", np.round(100 * np.array(interval([x, y], lambda a, b: 1 - a / b)), 1))
costs, _ = unseen()   # language models of the portable-rule search, seed means on the 50 unseen systems
for key in ("Portable mean", "Cost Haiku mean", "Cost Gemma mean", "GP mean"):
    for ref in ("R-cb+cap", "GP mean"):
        if key != ref:
            x, y = costs[key].to_numpy(), costs[ref].to_numpy()
            print(f"unseen systems, {key} {x.mean():.3f}, saving against {ref}: {100 * (1 - x.mean() / y.mean()):.1f}", np.round(100 * np.array(interval([x, y], lambda a, b: 1 - a / b)), 1))
print(count, "values agree with the sources")
