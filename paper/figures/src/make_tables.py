"""Tables of the portable-rule results: one .tex file per table, computed from results/population."""
import json

from w2style import *

inside, systems = unseen()
BEST = "R-cb+cap"
printed = pd.read_csv(DATA / "per_system.csv").query("arm == 'cost units, Sonnet' and seed == 3 and variant == 'pruned'").set_index("system")
inside["Printed"] = printed.normalized.loc[inside.index]  # the rule of Fig. "Portable rule": pruned rule of seed 3
assert inside[list(HAND_RULES)].mean().idxmin() == BEST, "best hand-written rule on the unseen systems"
HAND_NAMES = {k: v.replace(" rule", "") for k, v in HAND_RULES.items()}  # they stand under the heading "Hand-written rules"
masks = {"All": np.ones(50, bool), "kofn": (systems.family == "struct_uc").to_numpy(), "farm": (systems.family == "owf").to_numpy(),
         **{s: (systems.stratum == s).to_numpy() for s in ("small", "medium", "large")}}


def body(rows, columns, bold):
    """LaTeX rows from (label, {column: text}); in every column of `bold` the lowest displayed value is set in bold."""
    lines, number = [], lambda t: float(t.split()[0].replace("$-$", "-"))
    best = {c: min(number(r[1][c]) for r in rows if r[1]) for c in bold}
    for label, cells in rows:
        if cells is None:
            lines.append(rf"\multicolumn{{{len(columns) + 1}}}{{@{{}}l}}{{\textit{{{label}}}}} \\")
            continue
        out = []
        for c in columns:
            t = cells[c]
            if c in bold and number(t) == best[c]:
                first, *rest = t.split(" ", 1)
                t = " ".join([rf"\textbf{{{first}}}", *rest])
            out.append(t)
        lines.append(f"{label} & " + " & ".join(out) + r" \\")
    return "\n".join(lines)


def signed(v, digits=1):
    t = f"{v:.{digits}f}"
    t = t.replace("-", "") if float(t) == 0 else t
    return t.replace("-", "$-$")


def table(name, caption, spec, head, rows, note, size=""):
    text = rf"""\begin{{table}}[tbp]
\centering
\caption{{{caption}}}
\label{{tab:{name}}}
{size}\begin{{tabular}}{{{spec}}}
\toprule
{head}
\midrule
{rows}
\bottomrule
\end{{tabular}}
"""
    if note:
        text += rf"""
\vspace{{4pt}}
\noindent\begin{{minipage}}{{\textwidth}}
\textit{{\textbf{{Note:}} {note}}}
\end{{minipage}}
"""
    (TABLES / f"tab_{name}.tex").write_text(text + "\\end{table}\n")


# ---------------------------------------------------------------- portable rule on the unseen systems
rows, record = [], []
groups = [("Portable rule", [(f"Portable {s}", f"Seed {s}") for s in (1, 2, 3)] + [("Portable mean", "Mean of the seeds"), ("Printed", "Printed rule (Seed 3, pruned)")]),
          ("Genetic programming", [(f"GP {s}", f"Seed {s}") for s in (1, 2, 3)] + [("GP mean", "Mean of the seeds")]),
          ("Hand-written rules", [(k, v) for k, v in HAND_NAMES.items()])]
for title, members in groups:
    rows.append((title, None))
    for key, label in members:
        v, r = inside[key].to_numpy(), inside[BEST].to_numpy()
        cells = {c: f"{v[m].mean():.3f}" for c, m in masks.items()}
        low, high = interval(v)
        s = 100 * (1 - v.mean() / r.mean())
        slow, shigh = (100 * q for q in interval([v, r], lambda a, b: 1 - a / b))
        cells["saving"] = "--" if key == BEST else f"{signed(s)} [{signed(slow)}, {signed(shigh)}]"
        rows.append((rf"\hspace{{0.6em}}{label}", cells))
        record.append(dict(table="unseen", rule=key, **{c: v[m].mean() for c, m in masks.items()}, low=low, high=high, saving=s, saving_low=slow, saving_high=shigh))
columns = ["All", "kofn", "farm", "small", "medium", "large", "saving"]
table("unseen", "Normalized cost on the 50 unseen systems. Bold marks the lowest normalized cost in each column", r"@{}l@{\hspace{9pt}}c"+r"@{\hspace{9pt}}c"*6+"@{}",
      r""" & & $k$-out- & Wind & & & & Saving \\
Rule & All & of-$n$ & farm & Small & Medium & Large & (\%) \\""",
      body(rows, columns, ["All", "kofn", "farm", "small", "medium", "large"]),
      "Saving is the reduction of the mean normalized cost relative to the cost-benefit rule with limited inspections, the best hand-written rule, with its 95\\% interval.")

# ---------------------------------------------------------------- price of portability
one = [json.loads(p.read_text()) for p in sorted((DATA / "one").glob("*.json"))]
assert len(one) == 8
csv = pd.read_csv(DATA / "one.csv").pivot(index="system", columns="rule", values="gap")
for d in one:
    assert all(abs(csv.loc[d["system"], k] - v) < 1e-5 for k, v in d["gap"].items())
cpu = pd.DataFrame([r for r in map(json.loads, open(ROOT / "results/pilot/per_system.jsonl")) if r["system"] in csv.index]).pivot(index="system", columns="rule", values="cpu").astype(float)
applied = {r["system"]: r["rules"] for r in map(json.loads, open(ROOT / "results/pilot/applied.jsonl"))}


def best_of_five(system):
    """Scoring cost of the hand-written rule, tuned for the system, that has the lowest cost on separate search episodes."""
    rules = applied[system]
    return rules[min(HAND_RULES, key=lambda k: rules[k]["own_search"])]["own"]


gap = pd.DataFrame({d["system"]: {
    "portable": np.mean([d["gap"][f"portable {s}"] for s in (1, 2, 3)]), "tuned": np.mean([d["gap"][f"portable tuned {s}"] for s in (1, 2, 3)]),
    "cb": d["gap"]["R-cb tuned"], "fixed": best_of_five(d["system"]) / d["cost"]["searched"] - 1, "search": 0.0} for d in one}).T * 100
size = {d["system"]: d["n"] for d in one}
cell = lambda s: ("k" if "struct" in s else "w") + ("small" if size[s] <= 10 else "large")   # noqa: E731
cells = np.array([cell(s) for s in gap.index])
effort = {"portable": ("0", "0"), "tuned": ("0", "7--8"), "cb": ("0", f"{cpu['R-cb'].mean():.0f}"), "fixed": ("0", f"{cpu.sum(axis=1).mean():.0f}"),
          "search": ("400", f"{np.mean([d['cpu_hours'] for d in one]) * 3600:,.0f}")}
names = {"portable": "Portable rule, unchanged", "tuned": "Portable rule, constants tuned", "cb": "Cost-benefit rule, constants tuned", "fixed": "Best of five hand-written rules, tuned",
         "search": "Rule found for the system"}
order = ["ksmall", "klarge", "wsmall", "wlarge"]
rows = []
for key, label in names.items():
    c = {o: signed(gap.loc[cells == o, key].mean()) for o in order} | {"all": signed(gap[key].mean()), "calls": effort[key][0], "cpu": effort[key][1]}
    rows.append((label, c))
    record.append(dict(table="price", rule=key, **{o: gap.loc[cells == o, key].mean() for o in order}, All=gap[key].mean(), calls=effort[key][0], cpu=effort[key][1]))
table("price", "Cost above that of the rule found for the system (\\%) and computing effort for a new system. Bold marks the lowest cost in each column", r"@{}l@{\hspace{6pt}}rrrrr@{\hspace{10pt}}r@{\hspace{9pt}}r@{}",
      r""" & \multicolumn{2}{c}{$k$-out-of-$n$} & \multicolumn{2}{c}{Wind farm} & All & Model & CPU \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}
Option & Small & Large & Small & Large & eight & calls & time (s) \\""",
      body(rows, order + ["all", "calls", "cpu"], order + ["all"]),
      "Each group comprises two systems. Values of the portable rule are means over three seeds. The best of the five hand-written rules is chosen on separate episodes and reported on the test episodes. The CPU time for tuning the portable rule is an estimate.")

# ---------------------------------------------------------------- the same comparison system by system (supplement)
rows = []
label = {"struct_uc": "$k$-out-of-$n$", "owf": "Wind farm"}
columns = ["n", "P1", "P2", "P3", "T1", "T2", "T3", "cb", "fixed", "searched"]
for d in sorted(one, key=lambda d: ("owf" in d["system"], d["n"])):
    family = "owf" if "owf" in d["system"] else "struct_uc"
    v = {"n": d["n"], **{f"P{s}": 100 * d["gap"][f"portable {s}"] for s in (1, 2, 3)}, **{f"T{s}": 100 * d["gap"][f"portable tuned {s}"] for s in (1, 2, 3)},
         "cb": gap.loc[d["system"], "cb"], "fixed": gap.loc[d["system"], "fixed"]}
    rows.append((label[family], v, d["cost"]["searched"]))
lines = []
for name, v, c in rows:
    low = min(0.0, *(round(v[k], 1) for k in v if k != "n"))
    text = [str(v["n"])] + [rf"\textbf{{{signed(v[k])}}}" if round(v[k], 1) == low else signed(v[k]) for k in v if k != "n"]
    cost = f"{c:,.2f}"
    lines.append(f"{name} & " + " & ".join(text + [rf"\textbf{{{cost}}}" if low == 0 else cost]) + r" \\")
means = [np.mean([v[k] for _, v, _ in rows]) for k in columns[1:9]]
lines.append(r"\midrule" + "\nMean &  & " + " & ".join(signed(m) for m in means) + r" & \\")
table("price_systems", "Cost above that of the rule found for the system (\\%), by system. Bold marks the lowest cost in each row", r"@{}l@{\hspace{5pt}}r@{\hspace{8pt}}rrr@{\hspace{9pt}}rrr@{\hspace{8pt}}rr@{\hspace{7pt}}r@{}",
      r""" & & \multicolumn{3}{c}{Portable, unchanged} & \multicolumn{3}{c}{Portable, tuned} & Cost- & Best & Searched \\
\cmidrule(lr){3-5}\cmidrule(lr){6-8}
Type & $n$ & 1 & 2 & 3 & 1 & 2 & 3 & benefit & of five & rule, cost \\""", "\n".join(lines),
      "Columns 1 to 3 are the search seeds. The cost-benefit rule and the best of the five hand-written rules are tuned for the system.", size="\\setlength{\\tabcolsep}{4pt}\n")

# ---------------------------------------------------------------- decision table (draft)
g = gap.mean()
P = r">{\raggedright\arraybackslash}p"
table("decision", "Options for a new system", rf"@{{}}{P}{{1.45in}}{P}{{2.45in}}{P}{{1.0in}}{P}{{1.1in}}@{{}}",
      r"Option & Choose it when & Cost above the rule found for the system (\%) & Effort for the system \\",
      "\\addlinespace\n".join([
          rf"Portable rule, unchanged & A rule is needed at once and no simulation of the system is run; at most one factor lies outside the training ranges & {signed(g.portable)} & None \\",
          rf"Portable rule, constants tuned & The system can be simulated and one common structure is wanted for the portfolio & {signed(g.tuned)} & 7--8 CPU s \\",
          rf"Hand-written rules, tuned & The system can be simulated and different forms are acceptable across the portfolio & {signed(g.fixed)} & {effort['fixed'][1]} CPU s \\",
          rf"Rule found for the system & The system is costly enough to justify a search of its own & 0 & 400 model calls, {np.mean([d['cpu_hours'] for d in one]) * 60:.0f} CPU min \\"]),
      "Costs are means over the eight systems of Table~\\ref{tab:price}.")
pd.DataFrame(record).to_csv(TABLES / "tables_data.csv", index=False, float_format="%.6g")
