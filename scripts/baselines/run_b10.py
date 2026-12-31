"""Tune the heuristic decision rules of the reliability literature on the IMP-MARL settings.

Every form is tuned with the budget of one rule structure of the main search (900 evaluations in
the small and 300 in the large settings) on the search stream, once per tuner seed. The tuned rule is then simulated
on the score stream. ``b10_runs.csv`` holds one row per setting, form and seed; ``b10.csv`` holds one row per
setting and form. Runs that are in ``b10_runs.csv`` already are not repeated. The column ``chosen`` marks, per
setting, the form and the seed with the lowest cost in the final comparison of the tuner, which uses the search
stream only.

    python scripts/baselines/run_b10.py --out results/baselines
"""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from evoim.baselines.decision_rules import decision_rule, forms_for, start_constants  # noqa: E402
from evoim.evaluator import evaluate, standard_error  # noqa: E402
from evoim.program import load_program  # noqa: E402
from evoim.settings import IMP_MARL, get_setting  # noqa: E402
from evoim.tuner import tune  # noqa: E402

EVALUATIONS = {"small": (2, 450), "large": (1, 300)}             # starts, evaluations per start
RUNS = ("setting", "form", "seed", "constants", "complexity", "search_cost", "score_cost", "score_se", "expert_cost",
        "difference", "difference_se", "inspections", "repairs", "inspection_cost", "repair_cost", "risk_cost",
        "campaign_cost", "score_episodes", "tuner_evaluations", "tuner_episodes", "tuner_seconds")
SUMMARY = ("setting", "form", "complexity", "cost", "se", "expert_cost", "difference", "difference_se",
           "median_over_seeds", "lowest_over_seeds", "highest_over_seeds", "seeds", "score_episodes", "chosen",
           "chosen_seed", "constants")


def run(setting, form, seed, env, expert, episodes):
    program = load_program(decision_rule(form, setting.n, setting.horizon))
    starts, evaluations = EVALUATIONS[setting.size_class]
    given = start_constants(form, program.constants, setting.expert_constants["interval"],
                            setting.expert_constants["count"])
    begin = time.perf_counter()
    tuned = tune(program, env, given, starts, evaluations, setting.episodes.tune, seed=seed)
    seconds = time.perf_counter() - begin
    result = evaluate(program, tuned.constants, env, episodes, "score", collect=True)
    gap = result.cost - expert.cost
    count = {code: result.behavior.per_component(code) * setting.n if code in result.behavior.codes else 0.0
             for code in (1, 2)}
    return {"setting": setting.name, "form": form, "seed": seed, "constants": json.dumps(tuned.constants),
            "complexity": program.complexity, "search_cost": tuned.cost, "score_cost": result.mean,
            "score_se": result.se, "expert_cost": expert.mean, "difference": gap.mean(),
            "difference_se": standard_error(gap), "inspections": count[1], "repairs": count[2],
            "inspection_cost": result.parts["inspection"], "repair_cost": result.parts["repair"],
            "risk_cost": result.parts["risk"], "campaign_cost": result.parts.get("campaign", 0.0),
            "score_episodes": episodes, "tuner_evaluations": tuned.evaluations, "tuner_episodes": tuned.episodes,
            "tuner_seconds": seconds}


def summarize(rows):
    out = []
    for name in dict.fromkeys(r["setting"] for r in rows):
        mine = [r for r in rows if r["setting"] == name]
        best = min(mine, key=lambda r: r["search_cost"])
        for form in dict.fromkeys(r["form"] for r in mine):
            runs = sorted((r for r in mine if r["form"] == form), key=lambda r: r["seed"])
            costs = [r["score_cost"] for r in runs]
            shown = best if best["form"] == form else runs[0]
            out.append({"setting": name, "form": form, "complexity": shown["complexity"], "cost": shown["score_cost"],
                        "se": shown["score_se"], "median_over_seeds": float(np.median(costs)),
                        "lowest_over_seeds": min(costs), "highest_over_seeds": max(costs), "seeds": len(runs),
                        "chosen": int(best["form"] == form), "chosen_seed": shown["seed"],
                        **{k: shown[k] for k in ("expert_cost", "difference", "difference_se", "score_episodes",
                                                 "constants")}})
    return out


def read(path) -> list[dict]:
    """Rows of an earlier run with numbers instead of text."""
    if not path.exists():
        return []
    text = ("setting", "form", "constants")
    whole = ("seed", "complexity", "score_episodes", "tuner_evaluations", "tuner_episodes")
    with open(path, newline="") as f:
        return [{k: v if k in text else (int(v) if k in whole else float(v)) for k, v in row.items()}
                for row in csv.DictReader(f)]


def write(path, names, rows):
    with open(path, "w", newline="") as f:
        table = csv.DictWriter(f, names)
        table.writeheader()
        for r in rows:
            table.writerow({k: f"{v:.6g}" if isinstance(v, float) else v for k, v in ((k, r[k]) for k in names)})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("settings", nargs="*", default=list(IMP_MARL))
    parser.add_argument("--seeds", type=int, default=5, help="tuner seeds in the small settings")
    parser.add_argument("--correlated-seeds", type=int, default=2, help="the same with correlated components")
    parser.add_argument("--large-seeds", type=int, default=1, help="tuner seeds in the large settings")
    parser.add_argument("--score-episodes", type=int, default=10_000)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = read(out / "b10_runs.csv")
    done = {(r["setting"], r["form"], r["seed"]) for r in rows}
    order = sorted(args.settings or IMP_MARL, key=lambda s: (get_setting(s).size_class == "large", get_setting(s).n))
    for name in order:
        setting = get_setting(name)
        seeds = (args.large_seeds if setting.size_class == "large" else
                 args.correlated_seeds if setting.correlated else args.seeds)
        missing = [(f, s) for f in forms_for(setting.family) for s in range(seeds) if (name, f, s) not in done]
        if not missing:
            continue
        env = setting.make_env()
        expert = evaluate(setting.heuristic, None, env, args.score_episodes, "score")
        for form, seed in missing:
            r = run(setting, form, seed, env, expert, args.score_episodes)
            rows.append(r)
            print(f"{name:18s} {form:22s} seed {seed} search {r['search_cost']:.2f} score {r['score_cost']:.2f} "
                  f"({r['score_se']:.2f}) expert {r['expert_cost']:.2f} | {r['constants']} | "
                  f"{r['tuner_seconds']:.1f} s, load {os.getloadavg()[0]:.0f}", flush=True)
            write(out / "b10_runs.csv", RUNS, rows)
        write(out / "b10.csv", SUMMARY, summarize(rows))
    print("done", flush=True)


if __name__ == "__main__":
    main()
