"""What is lost when a rule is found for one system instead of the population.

    python scripts/population/single_transfer.py [--workers 2]

The eight rules of the individual searches (results/population/one/*.json, Gemma 4 12B, 400 calls) are applied to the 50 test systems:
  A  structure and constants as found for the rule's own system
  B  the same structure, constants tuned on the 12 training systems with score.retune (full budget, search stream)
Both are scored as in score.py (score stream, episodes 0 to 1,999) and normalized by the reference costs of per_system.csv. A rule that
fails on a system has no value there; the reason is listed. One rule fails on every wind farm because of an array shape; a copy with
the shape corrected (rows "shape corrected") is kept apart from the results.
Writes single_transfer.csv, .md and .json (constants, objectives and costs; also the cache: delete it to compute everything again).
"""
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from setup import OUT, PILOT, load_program, options, records, systems  # isort: skip
import score

from evoim.evaluator import evaluate
from evoim.population import search
from evoim.program import ProgramError

STORE = OUT / "single_transfer.json"
SEED = 101                                              # 100 + seed of the search, as in score.py; all eight searches have seed 1
SHAPE = ('np.ones((system["units"], 1))', "np.ones((1, 1))")
GEMMA, SONNET, HAND = "Gemma 4 12B, population", "Sonnet, population", "R-cb+cap"
TYPE = {"struct_uc": "k-out-of-n", "owf": "wind farm"}

test = systems("test")
names = [s.name for s in test]
info = {s.name: s for s in test}
applied = {r["system"]: r["rules"] for r in records(PILOT / "applied.jsonl")}
b = np.array([min(v[k] for v in applied[n].values() for k in ("own", "transfer")) for n in names])


# ------------------------------------------------------------------------------------------ simulation
def costs(text):
    """Mean cost per test system, and the reason for every system on which the rule fails."""
    program, cost, failed = load_program(text), {}, {}
    for s in test:
        try:
            cost[s.name] = evaluate(program, None, search.make_env(s), 2000, "score").mean
        except ProgramError as err:
            failed[s.name] = f"{err.kind}: {err.message}"
    return dict(text=text, cost=cost, failed=failed)


def tuned(text):
    """Variant B, or the reason why the rule cannot be tuned on the training systems."""
    t = search.training(options("cost"))
    program, failed = load_program(text), {}
    for name, env in zip(t.names, t.envs):
        try:
            evaluate(program, None, env, 200)
        except ProgramError as err:
            failed[name] = f"{err.kind}: {err.message}"
    if failed:
        return dict(text=None, cost={}, failed=failed)
    before = score.objective(t, text)
    new, _ = score.retune(t, text, SEED)
    return {**costs(new), "constants": load_program(new).clean_constants(), "objective_before": before, "objective_after": score.objective(t, new)}


def task(name, variant, text):
    return name, variant, (costs if variant.startswith("A") else tuned)(text)


# ------------------------------------------------------------------------------------------ stored results and checks
def stored():
    """Normalized costs of per_system.csv: rule -> value per test system, as numbers and as printed."""
    out, printed = {}, {}
    with open(OUT / "per_system.csv") as f:
        for r in csv.DictReader(f):
            if r["variant"] in ("best", "population constants"):
                out.setdefault((r["arm"], r["seed"]), {})[r["system"]] = float(r["normalized"])
                printed.setdefault((r["arm"], r["seed"]), {})[r["system"]] = r["normalized"]
    return {k: np.array([v[n] for n in names]) for k, v in out.items()}, printed


def check_population_rule(printed):
    label = "population_cost__population300__full__gemma-4-12b__s2"
    text = (OUT / "rules" / f"{label}__best.py").read_text()
    kept = json.loads((OUT / "scores" / f"{label}.json").read_text())["best"]
    new = costs(text)
    assert not new["failed"]
    x = np.array([new["cost"][n] for n in names])
    old = np.array([kept["test"][n]["cost"] for n in names])
    same = sum(f"{v:.6g}" == printed["cost units, Gemma 4 12B", "2"][n] for n, v in zip(names, x / b))
    assert same == 50, f"stored normalized costs reproduced on {same} of 50 systems"
    assert np.allclose(x, old, rtol=1e-12, atol=0)
    return (f"Check 1: Gemma population rule, seed 2: {same} of 50 normalized costs equal per_system.csv in all printed digits, mean {(x / b).mean():.5f}; "
            f"largest relative difference from the full-precision score {np.abs(x / old - 1).max():.1e}.")


# ------------------------------------------------------------------------------------------ statistics
def interval(f, size):
    """95% bootstrap interval over systems, generator and seed of analyze.py."""
    draws = np.random.default_rng(1).integers(0, size, (10_000, size))
    return np.quantile(f(draws), (0.025, 0.975))


def against(x, y):
    """Relative difference of the means, %, with its interval, and the number of systems on which x is dearer."""
    low, high = interval(lambda d: x[d].mean(1) / y[d].mean(1) - 1, x.size)
    return f"{100 * (x.mean() / y.mean() - 1):+.1f} [{100 * low:.1f}, {100 * high:.1f}] ({(x > y).sum()} of {x.size})"


def mean(x):
    return f"{x.mean():.3f}" if x.size else ""


def table(head, rows):
    return ["", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows]


def report(done, rules, old, checks):
    family = np.array([s.family for s in test])
    stratum = np.array([s.stratum for s in test])
    fixed = [n for n in rules if "A corrected" in done[n]]
    compare = {f"{arm} {s}": old[key, str(s)] for arm, key in ((GEMMA, "cost units, Gemma 4 12B"), (SONNET, "cost units, Sonnet")) for s in (1, 2, 3)}
    for arm in (GEMMA, SONNET):
        compare[f"{arm}, mean"] = np.mean([compare[f"{arm} {s}"] for s in (1, 2, 3)], axis=0)
    compare[HAND] = old[HAND, ""]
    three = (f"{GEMMA}, mean", f"{SONNET}, mean", HAND)

    def values(name, variant):
        return np.array([done[name][variant]["cost"].get(n, np.nan) for n in names]) / b

    rows = [dict(rule=r, variant=v[0], shape_corrected=v.endswith("corrected"), system=n, own_system=n == r, rule_type=TYPE[info[r].family], type=TYPE[info[n].family],
                 size_class=info[n].stratum, n=info[n].n, normalized="" if np.isnan(x) else f"{x:.6g}", status="ok" if not np.isnan(x) else "fails" if v[0] == "A" else "not tuned")
            for r in rules for v in done[r] for n, x in zip(names, values(r, v))]
    with open(OUT / "single_transfer.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    lines = ["# Rules found for one system, applied to the other unseen systems", "",
             "Normalized cost: mean cost of 2,000 episodes of the score stream / reference cost of the system (as per_system.csv). "
             "A: rule as found for its own system. B: same structure, constants tuned on the 12 training systems (score.retune, seed 101). "
             "The headline leaves out the rule's own system (49 systems). Intervals: 95% bootstrap over systems (10,000 draws, seed 1). Nothing is filled in where a rule fails.", ""] + checks
    for v in "AB":
        for label, use in ((v, {n: v for n in rules}), (f"{v}, shape corrected", {n: f"{v} corrected" if n in fixed else v for n in rules})):
            if label != v and not fixed:
                continue
            lines += ["", f"## Variant {label}"]
            body, head49, matrix, short = [], [], [], []
            for r in rules:
                x = values(r, use[r])
                other, ok = np.array(names) != r, ~np.isnan(x)
                full = np.where(other, x, np.nan)
                matrix.append(full)
                m = other & ok
                if not m.any():
                    short.append(r)
                    continue
                c = {k: y[m].mean() for k, y in compare.items()}
                if m.sum() == 49:
                    head49.append((r, x[m].mean(), c))
                else:
                    short.append(r)
                same = family == info[r].family
                body.append([r, TYPE[info[r].family], info[r].stratum, int(m.sum()), mean(x[m]), f"{np.median(x[m]):.3f}", f"{x[m].max():.2f}", mean(x[ok]) if ok.all() else "", f"{x[names.index(r)]:.3f}",
                             mean(x[m & same]), mean(x[m & ~same])] + [mean(x[m & (stratum == s)]) for s in ("small", "medium", "large")]
                            + [f"{c[k]:.3f}" for k in three] + [against(x[m], compare[k][m]) for k in (three[0], HAND)])
            lines += table(["Rule found for", "Type", "Size", "Systems", "Mean, without own", "Median", "Largest", "Mean, all 50", "Own system", "Same type", "Other type", "Small", "Medium", "Large",
                            "Gemma population mean, same systems", "Sonnet mean, same systems", "R-cb+cap, same systems", "Against Gemma mean, % (dearer on)", "Against R-cb+cap, % (dearer on)"],
                           body if label == v else [q for q in body if q[0] in fixed])
            if short:
                lines += ["", f"Not on 49 systems: {', '.join(short)}."]
            h = np.array([q[1] for q in head49])
            lines += ["", f"Rules with a value on all 49 systems: {h.size}; mean {h.mean():.3f}, minimum {h.min():.3f}, maximum {h.max():.3f}. Number that cost more on their 49 systems than: "
                      + "; ".join(f"{k} {sum(q[1] > q[2][k] for q in head49)}" for k in compare) + "."]
            matrix = np.array(matrix)
            alike = np.array([[info[r].family == f for f in family] for r in rules])
            body = []
            for what, keep in (("all rules", np.ones_like(alike)), ("rules found on the same type", alike), ("rules found on the other type", ~alike)):
                q = np.where(keep, matrix, np.nan)
                x = np.nanmean(q, axis=0)
                count = (~np.isnan(q)).sum(0)
                for place, m in (("50 unseen", np.ones(50, bool)), ("k-out-of-n", family == "struct_uc"), ("wind farm", family == "owf")):
                    body.append([what, place, f"{count[m].min()} to {count[m].max()}", f"{x[m].mean():.3f}", f"{np.median(x[m]):.3f}"] + [against(x[m], compare[k][m]) for k in three])
            lines += ["", "Pooled: per unseen system the mean normalized cost of the single-system rules that were not found on it; relative difference of the means over the systems, %, "
                      "with interval, and the number of systems on which the single-system rules are dearer."]
            lines += table(["Single-system rules", "Systems", "Rules per system", "Mean", "Median", "Against Gemma population mean", "Against Sonnet mean", "Against R-cb+cap"], body if label == v else body[:3])
    lines += ["", "## Failures"]
    for r in rules:
        for v in done[r]:
            failed = done[r][v]["failed"]
            if failed:
                first = next(iter(failed))
                lines.append(f"- {r}, variant {v}: {len(failed)} systems ({', '.join(failed)}); {first}: {failed[first]}")
    lines += ["", "## Constants of variant B"]
    lines += table(["Rule", "Objective on the training systems before and after (search episodes 200 to 2,199)", "Constants"],
                   [[r + (", shape corrected" if v != "B" else ""), f"{done[r][v]['objective_before']:.4f}, {done[r][v]['objective_after']:.4f}", ", ".join(f"{k} {c}" for k, c in done[r][v]["constants"].items())]
                    for r in rules for v in done[r] if "constants" in done[r][v]])
    (OUT / "single_transfer.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    old, printed = stored()
    checks = [check_population_rule(printed)]
    print(checks[0], flush=True)
    single = {d["system"]: d for d in (json.loads(f.read_text()) for f in sorted((OUT / "one").glob("*.json")))}
    rules = [n for n in names if n in single]
    assert len(rules) == 8
    done = json.loads(STORE.read_text()) if STORE.exists() else {}

    def run(jobs):
        with ProcessPoolExecutor(a.workers) as pool:
            for f in as_completed([pool.submit(task, *j) for j in jobs if j[1] not in done.get(j[0], {})]):
                name, variant, result = f.result()
                done.setdefault(name, {})[variant] = result
                done[name] = dict(sorted(done[name].items()))
                STORE.write_text(json.dumps({k: done[k] for k in rules if k in done}, indent=1) + "\n")
                print(name, variant, len(result["failed"]), "failures", flush=True)

    run([(n, "A", single[n]["text"]) for n in rules])
    for n in rules:
        assert done[n]["A"]["text"] == single[n]["text"]
        assert done[n]["A"]["cost"][n] == single[n]["cost"]["searched"], f"{n}: {done[n]['A']['cost'][n]} is not {single[n]['cost']['searched']}"
    checks.append("Check 2: the cost of each of the eight rules on its own system equals the stored cost of the individual search exactly.")
    print(checks[1], flush=True)
    corrected = {n: single[n]["text"].replace(*SHAPE) for n in rules if done[n]["A"]["failed"] and SHAPE[0] in single[n]["text"]}
    run([(n, "A corrected", text) for n, text in corrected.items()])
    for n in corrected:                                 # the correction changes nothing where the rule works
        assert all(done[n]["A corrected"]["cost"][s] == c for s, c in done[n]["A"]["cost"].items())
    run([(n, "B", single[n]["text"]) for n in rules] + [(n, "B corrected", text) for n, text in corrected.items()])
    bad = sum(len(d["A"]["failed"]) for d in done.values())
    checks.append(f"Check 3: variant A gives a valid action for every component in {8 * 50 - bad} of 400 pairs of rule and system; {bad} pairs fail (see Failures).")
    report(done, rules, old, checks)


if __name__ == "__main__":
    main()
