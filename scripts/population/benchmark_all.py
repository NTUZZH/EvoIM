"""The portable rules on every benchmark setting whose model the population covers (score stream, simulator).

    python scripts/population/benchmark_all.py anchors    stored costs that must be reproduced exactly
    python scripts/population/benchmark_all.py run        costs of the four rules, results/population/benchmark_all.csv
    python scripts/population/benchmark_all.py report     results/population/benchmark_all.md
    python scripts/population/benchmark_all.py rules      results/population/final_rules.jsonl for scripts/final_eval.py --rules

Settings: uncorrelated k-out-of-n systems with and without campaign cost, and the wind farms with per-level accounting. Each is
the member of the population with all factors 1. Rules: the printed rule (pruned rule of seed 3) and the best rules of seeds 1
to 3, structure and constants unchanged. Episodes 2,000,000 to 2,009,999 of the score stream, the block of
``score.py`` (benchmark.csv) and of ``results/main/settings.csv``, so comparisons with the expert heuristic and with the
rules searched for a setting are paired. The test stream is not used.
"""
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from setup import OUT, ROOT, load_program, systems  # isort: skip

from evoim.evaluator import evaluate, standard_error
from evoim.population import search
from evoim.population.envs import System
from evoim.population.sample import benchmark
from evoim.settings import TURBINES, get_setting

FIRST, EPISODES = 2_000_000, 10_000
NAME = "population_cost__population__full__claude-sonnet-5-6__s{}__{}.py"
RULES = {"printed": (3, "pruned"), "seed 1": (1, "best"), "seed 2": (2, "best"), "seed 3": (3, "best")}
SETTINGS = benchmark() + [System(f"owf_{u}", "owf", 2 * u, 0, False, group="benchmark") for u in TURBINES]
FACTORS = ("inspect_factor", "failure_factor", "campaign_factor", "speed", "detection")


def text(rule):
    """Rule text without the comment line in front of it."""
    return (OUT / "rules" / NAME.format(*RULES[rule])).read_text().split("\n", 1)[1]


NOTES = """## Notes

- All four rules run on all 15 settings unchanged in the simulators of `evoim/population/envs.py`, which supply the fields in money, `tolerated` and `units`. The
  environments of `evoim/settings.py` and `evoim/official.py` do not supply them, so `scripts/final_eval.py` cannot evaluate these rules as it stands.
- struct_uc_3_cc: two of the three searches returned the expert heuristic, so the searched median equals it there.
- owf_1_per_level: the rules recognize a k-out-of-n system by `units == 1` and therefore treat the single turbine as one.
- Not run. Wind farms with official accounting: the beliefs, and so all fields, are the same, and the simulator with per-level accounting only has to charge the official cost; the
  fields in money then no longer describe what is charged. Correlated systems (struct_c): the simulator and the quantities are written for independent components, so
  the lookahead would have to be derived again with the common factor."""


def label(system):
    """Name of the setting. The random numbers depend on the name of the system, which is owf_N for both kinds of accounting."""
    return system.name + ("_per_level" if system.family == "owf" else "")


def table(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def reference():
    return {r["setting"]: r for r in table(ROOT / "results/main/settings.csv")}


def costs(system, program):
    return evaluate(load_program(program), None, search.make_env(system), EPISODES, "score", FIRST)


def job(task):
    system, rule = task
    r = costs(system, text(rule))
    folder = ROOT / "runs/population/benchmark_all"
    folder.mkdir(exist_ok=True)
    np.save(folder / f"{label(system)}__{rule.replace(' ', '')}.npy", r.cost)
    return dict(setting=label(system), rule=rule, cost=r.mean, standard_error=r.se)


def anchors():
    """Benchmark costs stored by score.py, and the expert heuristic of settings.csv in the simulators of the population."""
    known = reference()
    for system in SETTINGS:
        setting = get_setting(label(system))
        assert (setting.n, setting.k or 0, setting.campaign_cost) == (system.n, system.k, system.campaign), system.name
        found = costs(system, setting.heuristic).mean
        assert found == float(known[label(system)]["expert"]), (system.name, found)
        print(f"{label(system)}: expert heuristic {found!r}, equal to settings.csv", flush=True)
    for rule, (seed, form) in RULES.items():
        stored = json.loads((OUT / "scores" / (NAME.format(seed, form).rsplit("__", 1)[0] + ".json")).read_text())[form]["benchmark"]
        for system in SETTINGS:
            if label(system) in stored:
                found = costs(system, text(rule)).mean
                assert found == stored[label(system)]["cost"], (rule, system.name, found)
                print(f"{label(system)}: {rule} {found!r}, equal to scores/ and benchmark.csv", flush=True)


def run():
    with ProcessPoolExecutor(2) as pool:
        rows = list(pool.map(job, [(s, r) for s in SETTINGS for r in RULES]))
    with open(OUT / "benchmark_all.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def show(x):
    return f"{x:.2f}" if x < 1000 else f"{x:.1f}"


def report():
    known, rows = reference(), {(r["setting"], r["rule"]): r for r in table(OUT / "benchmark_all.csv")}
    train = systems("train")
    spans = {f: ([s for s in train if s.family == f]) for f in ("struct_uc", "owf")}
    lines = ["# The portable rules on the benchmark settings", "",
             "Score stream, episodes 2,000,000 to 2,009,999, simulator; a preview, not the reported number. Rules unchanged in structure and constants "
             "(`rules/`): printed = pruned rule of seed 3; seeds = best rules of seeds 1 to 3. Expert heuristic and searched rules use the same episodes. "
             "Learned policies: published costs on other episodes (best or median of all published runs). Dynamic program: simulated separately. "
             "Percentages: printed rule against the column, negative = printed rule cheaper; ~ marks a difference below two standard errors "
             "(paired for expert and searched rules; for the others only the error of the printed rule is known, taken times the root of 2).", ""]
    fresh = ROOT / "runs/main/fresh"
    ahead = {}
    for family, title in (("struct_uc", "k-out-of-n systems, uncorrelated"), ("owf", "Wind farms, per-level accounting")):
        columns = {"expert": "Expert heuristic", "median": "Searched for the setting, median"}
        columns.update({"learned_best": "Learned, best", "learned_median": "Learned, median"} if family == "struct_uc" else {"reference_cost": "Dynamic program"})
        lines += [f"## {title}", "", "| Setting | Printed rule (SE) | Seeds 1, 2, 3 | Range of the seeds | " + " | ".join(columns.values()) + " |", "|" + "---|" * (4 + len(columns))]
        for s in (s for s in SETTINGS if s.family == family):
            mine = np.load(ROOT / f"runs/population/benchmark_all/{label(s)}__printed.npy")
            seeds, k = [float(rows[label(s), f"seed {i}"]["cost"]) for i in (1, 2, 3)], known[label(s)]
            cells = []
            for c in columns:
                value = float(k[c])
                if c == "expert":
                    se = standard_error(mine - np.load(fresh / f"{label(s)}__expert.npy"))
                elif c == "median":
                    runs = [np.load(p) for p in fresh.glob(f"{label(s)}__s?.npy")]
                    middle = min(runs, key=lambda x: abs(x.mean() - value))
                    assert abs(middle.mean() - value) < 1e-9, label(s)
                    se = standard_error(mine - middle)
                else:
                    se = 2 ** 0.5 * standard_error(mine)
                gap = mine.mean() - value
                near = abs(gap) < 2 * se
                ahead.setdefault((title, columns[c]), []).append((label(s), 100 * gap / value, near))
                cells.append(f"{show(value)} ({100 * gap / value:+.1f}%{' ~' if near else ''})")
            lines.append(f"| {label(s)} | {show(mine.mean())} ({standard_error(mine):.2f}) | {', '.join(map(show, seeds))} | {show(min(seeds))} to {show(max(seeds))} | " + " | ".join(cells) + " |")
        lines.append("")
    lines += ["## Where the printed rule is ahead and behind", "", "| Family | Against | Cheaper | Equal within the noise | Dearer | Mean difference, % |", "|---|---|---|---|---|---|"]
    for (title, column), found in ahead.items():
        groups = [[n for n, g, near in found if not near and g < 0], [n for n, g, near in found if near], [n for n, g, near in found if not near and g > 0]]
        lines.append(f"| {title} | {column} | " + " | ".join(f"{len(g)}{': ' if g else ''}{', '.join(g)}" for g in groups) + f" | {np.mean([g for _, g, _ in found]):+.1f} |")
    lines += ["", "## Position of the settings in the population", "",
              "Prices, deterioration speed and detection quality of all settings are the factors 1, inside the span of the training systems of both families:", ""]
    for f, group in spans.items():
        lines.append(f"- {f}: n {min(s.n for s in group)} to {max(s.n for s in group)}"
                     + (f", tolerated failures {min(s.n - s.k for s in group)} to {max(s.n - s.k for s in group)}" if f == "struct_uc" else "") + "; "
                     + ", ".join(f"{x} {min(getattr(s, x) for s in group):.2f} to {max(getattr(s, x) for s in group):.2f}" for x in FACTORS))
    lines += ["", "| Setting | n | Tolerated failures | Size in the span of the 12 training systems | Size in the range they were drawn from |", "|---|---|---|---|---|"]
    for s in SETTINGS:
        g, farm = spans[s.family], s.family == "owf"
        tolerated = "" if farm else s.n - s.k
        span = min(x.n for x in g) <= s.n <= max(x.n for x in g) and (farm or min(x.n - x.k for x in g) <= tolerated <= max(x.n - x.k for x in g))
        drawn = (4 if farm else 3) <= s.n <= 100
        lines.append(f"| {label(s)} | {s.n} | {tolerated} | {'yes' if span else 'no'} | {'yes' if drawn else 'no'} |")
    lines += ["", NOTES]
    (OUT / "benchmark_all.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def rules():
    with open(OUT / "final_rules.jsonl", "w") as f:
        for s in SETTINGS:
            for rule, (seed, form) in RULES.items():
                f.write(json.dumps(dict(setting=label(s), program=load_program(text(rule)).render(), label=f"portable rule, seed {seed}, {form}",
                                        procedure="portable", rule_seed=seed, form=form, printed=rule == "printed")) + "\n")


if __name__ == "__main__":
    {"anchors": anchors, "run": run, "report": report, "rules": rules}[sys.argv[1]]()
