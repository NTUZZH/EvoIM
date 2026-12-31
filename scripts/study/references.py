"""Reference costs for the search study: every reference policy on the same fresh episodes of the score stream.

Fresh episodes: ``FIRST`` to ``FIRST + EPISODES - 1`` of the score stream. No tuner and no search has used them. The
constants are tuned on the search stream. ``select_cost`` is the cost on the first episodes of the score stream, which
is the quantity that the main search sees; choices between seeds and structures use this column and never the fresh cost.

Parts, each of which skips the records that exist already:

    initial    expert heuristic with published constants, no action, and the initial rules of the main search tuned
               by the cascade of the main search (the state of a search before its first call), per tuner seed
    forms      literature forms, per tuner seed; constants come from ``results/baselines/b10_runs.csv`` if the
               run is there and are tuned with the same budget otherwise
    level0     rule that inspects and repairs level 0 only, wind farms
    runs       finished runs of genetic programming (gp) and of the threshold rule (threshold): the best and the reported rule
    partial    the same for runs that have not finished: the best rule so far
    pilot      rules of earlier searches, wind farms
    networks   released networks; ``select_cost`` comes from ``SELECT_NETWORK`` episodes of the search stream
    dynamic    policies of the dynamic program on a grid of beliefs

Every record is one line of ``records.jsonl``; the costs of the episodes are stored next to it for paired comparisons.

    python scripts/study/references.py initial --settings owf_1 --folder runs/study_refs
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts/baselines")]
from evoim.baselines.decision_rules import decision_rule, forms_for  # noqa: E402
from evoim.evaluator import evaluate, evaluate_structure, standard_error  # noqa: E402
from evoim.program import ProgramError, load_program  # noqa: E402
from evoim.settings import get_setting  # noqa: E402

FIRST, EPISODES = 2_000_000, 10_000
SELECT_NETWORK = 10_000
SEEDS = range(5)
EVALUATION = {"small": {"starts": 2, "evaluations": 450}, "large": {"starts": 1, "evaluations": 300}}
LEVEL0 = '''PARAMS = {"s": (2, 0, 10, "int"), "theta": (4e-4, 1e-6, 1e-1, "log")}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    top_level = assets["level"] == 0
    action = np.where(top_level & (t >= c["s"]), INSPECT, NO_ACTION)
    action = np.where(top_level & (pf > c["theta"]), REPAIR, action)
    return action, pf
'''


class Store:
    """Records of all parts. ``key`` identifies a policy within a setting."""

    def __init__(self, folder: Path):
        self.folder, self.file = folder, folder / "records.jsonl"
        (folder / "costs").mkdir(parents=True, exist_ok=True)
        rows = [json.loads(x) for x in self.file.read_text().splitlines()] if self.file.exists() else []
        self.known = {(r["setting"], r["key"]) for r in rows}

    def has(self, setting: str, key: str) -> bool:
        return (setting, key) in self.known

    def add(self, setting: str, key: str, cost: np.ndarray, **values) -> None:
        cost = np.asarray(cost)
        if cost.size != EPISODES:
            raise ValueError("a reported cost needs all fresh episodes")
        np.save(self.folder / "costs" / f"{setting}__{key}.npy", cost)
        row = {"setting": setting, "key": key, "cost": float(cost.mean()), "se": standard_error(cost),
               "episodes": cost.size, "first": FIRST, **values}
        with self.file.open("a") as f:
            f.write(json.dumps(row) + "\n")
        self.known.add((setting, key))
        print(f"{time.strftime('%H:%M:%S')} {setting} {key} {row['cost']:.3f} ({row['se']:.3f})", flush=True)


def counts(result, n: int) -> dict:
    b = result.behavior
    return {name: b.per_component(code) * n if code in b.codes else 0.0
            for code, name in ((1, "inspections"), (2, "repairs"))}


def measure(store: Store, name: str, key: str, text: str, constants: dict | None, env, **values) -> None:
    """Fresh cost of a program, and its cost on the episodes that the main search sees."""
    setting, program = get_setting(name), load_program(text)
    constants = program.clean_constants(constants)
    select = evaluate(program, constants, env, setting.episodes.score, "score").mean
    result = evaluate(program, constants, env, EPISODES, "score", FIRST, collect=True)
    store.add(name, key, result.cost, select_cost=select, complexity=program.complexity, constants=constants,
              parts=result.parts, **counts(result, setting.n), **values)


def tuned(name: str, text: str, seed: int):
    """The cascade of the main search for a program without a parent."""
    from evoim.backend import budget, problem
    spec = {"setting": name, "tuner": True, "options": EVALUATION[get_setting(name).size_class]}
    return evaluate_structure(problem(name), text, None, budget(spec, initial=True), seed=seed)


def initial(store, name, env, args):
    from evoim.prompts.initial import NO_ACTION, THRESHOLD
    setting = get_setting(name)
    for key, text in (("expert_published", setting.heuristic), ("no_action", NO_ACTION)):
        if not store.has(name, key):
            measure(store, name, key, text, None, env, group=key, policy=key)
    for rule, text in (("expert_heuristic", setting.heuristic), ("threshold", THRESHOLD)):
        for seed in SEEDS:
            key = f"initial__{rule}__{seed}"
            if not store.has(name, key):
                report = tuned(name, text, seed)
                measure(store, name, key, text, report.constants_after, env, group="initial_tuned", policy=rule, seed=seed,
                        tuner_episodes=report.tuner_episodes)


def forms(store, name, env, args):
    from run_b10 import read, run
    setting = get_setting(name)
    known = {(r["setting"], r["form"], r["seed"]): r for r in read(ROOT / "results/baselines/b10_runs.csv")}
    expert = None
    for form in forms_for(setting.family):
        for seed in SEEDS:
            key = f"form__{form}__{seed}"
            if store.has(name, key):
                continue
            row = known.get((name, form, seed))
            source = "b10_runs.csv"
            if row is None:
                source = "tuned for this table"
                if expert is None:
                    expert = evaluate(setting.heuristic, None, env, 10_000, "score")
                row = run(setting, form, seed, env, expert, 10_000)
            measure(store, name, key, decision_rule(form, setting.n, setting.horizon), json.loads(row["constants"]), env,
                    group="literature_form", policy=form, seed=seed, source=source, tuner_cost=row["search_cost"],
                    tuner_episodes=row["tuner_episodes"])


def level0(store, name, env, args):
    if get_setting(name).family != "owf":
        return
    if not store.has(name, "level0_published"):
        measure(store, name, "level0_published", LEVEL0, None, env, group="level0", policy="level0_published")
    for seed in SEEDS:
        key = f"level0__{seed}"
        if not store.has(name, key):
            measure(store, name, key, LEVEL0, tuned(name, LEVEL0, seed).constants_after, env, group="level0",
                    policy="level0_tuned", seed=seed)


def runs(store, name, env, args):
    from evoim.loop import read_calls
    for variant in ("gp", "threshold"):
        for folder in sorted((store.folder / "runs").glob(f"{name}__*__{variant}__none__s*")):
            path = folder / "summary.json"
            if not path.exists() or (summary := json.loads(path.read_text()))["status"] != "finished":
                continue
            seed = summary["search_seed"]
            for kind in ("best", "reported"):
                key = f"{variant}_{kind}__{seed}"
                if store.has(name, key):
                    continue
                record = next(r for r in read_calls(folder) if r["program_id"] == summary[kind]["id"])
                measure(store, name, key, record["program_text"], record["constants_after"], env, group=variant, policy=kind, seed=seed,
                        budget=summary["budget"], used=summary["calls"], simulated_episodes=summary["simulated_episodes"],
                        starts=summary.get("starts"), program_id=record["program_id"], program=record["program_text"],
                        evaluation_cpu_seconds=summary["evaluation_cpu_seconds"])


def partial(store, name, env, args):
    """The best rule so far of the runs that have not finished; the table shows it until the run is complete."""
    for variant in ("gp", "threshold"):
        for folder in sorted((store.folder / "runs").glob(f"{name}__*__{variant}__none__s*")):
            if (folder / "summary.json").exists() or not (folder / "calls.jsonl").exists():
                continue
            lines = (folder / "calls.jsonl").read_text().split("\n")[:-1]
            records = [r for r in map(json.loads, lines) if r["valid"] and r["stage3_cost"] is not None]
            used = sum(r["iteration"] > 0 for r in records)
            seed = json.loads((folder / "run.json").read_text())["search_seed"]
            key = f"{variant}_partial__{seed}__{used}"
            if not records or store.has(name, key):
                continue
            best = min(records, key=lambda r: (r["stage3_cost"], r["complexity"]))
            measure(store, name, key, best["program_text"], best["constants_after"], env, group=f"{variant}_partial",
                    policy="best", seed=seed, used=used, program_id=best["program_id"], program=best["program_text"],
                    simulated_episodes=sum(r["evaluation"]["simulated_episodes"] for r in records))


def pilot(store, name, env, args):
    if get_setting(name).family != "owf":
        return
    for path in sorted((args.pilot_rules).glob("owf_1_*.py")):
        key = f"pilot__{path.stem.removeprefix('owf_1_')}"
        if path.stem.endswith("_best") or store.has(name, key):
            continue
        try:
            measure(store, name, key, path.read_text(), None, env, group="pilot_rule", policy=path.stem)
        except ProgramError as error:                      # a rule written for two components only
            print(f"{name} {key}: {error}", flush=True)


def networks(store, name, env, args):
    from evoim.baselines.released_networks import AgentNetwork, Teacher, released_networks, run_teacher
    setting = get_setting(name)
    for r in released_networks(args.networks, name.removesuffix("_per_level")):
        key = f"network__{r.name}"
        if store.has(name, key):
            continue
        teacher = Teacher(AgentNetwork(r.path), setting.n, setting.horizon)
        select = run_teacher(teacher, env, SELECT_NETWORK, "search")[0].mean()
        cost, (inspections, repairs) = run_teacher(teacher, env, EPISODES, "score", FIRST)
        store.add(name, key, cost, select_cost=float(select), group="network", policy=r.method, seed=r.seed,
                  published=None if name.endswith("_per_level") else r.published, inspections=float(inspections),
                  repairs=float(repairs))


def dynamic(store, name, env, args):
    """Every turbine follows the policy of the one-turbine problem. With campaign cost, the turbine is charged a share of
    the campaign cost; several shares and grids are compared on the search stream."""
    from evoim.baselines.exact_farm import TurbineCosts, turbine_costs
    from evoim.baselines.grid_farm import GridTurbine, simulate_lookahead
    setting = get_setting(name)
    if setting.family != "owf" or store.has(name, "dynamic"):
        return
    official = not name.endswith("_per_level")
    base = turbine_costs(setting.units, setting.campaign_cost)
    shares = sorted({base.campaign, 0.0, 0.5, 2.0, 3.0, 5.0}) if setting.campaign_cost else [0.0]
    best = None
    for share in shares:
        for nodes in ((240, 160), (300, 200)):
            problem = GridTurbine(TurbineCosts(base.inspect0, base.inspect1, share), official, nodes)
            cost = simulate_lookahead(problem, env, 5_000, "search")[0].mean()
            print(f"{name} share {share} grid {nodes} estimate {setting.units * problem.value:.3f} search {cost:.3f}",
                  flush=True)
            if best is None or cost < best[0]:
                best = float(cost), share, nodes, setting.units * problem.value
            problem = None
    problem = GridTurbine(TurbineCosts(base.inspect0, base.inspect1, best[1]), official, best[2])
    cost, count = simulate_lookahead(problem, env, EPISODES, "score", FIRST)
    store.add(name, "dynamic", cost, select_cost=best[0], group="dynamic", policy="belief_grid", share=best[1],
              grid=best[2], estimate=best[3], inspections=float(count[0].sum()), repairs=float(count[1].sum()))


PARTS = {f.__name__: f for f in (initial, forms, level0, runs, partial, pilot, networks, dynamic)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("parts", nargs="+", choices=list(PARTS))
    parser.add_argument("--settings", nargs="+", required=True)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--networks", type=Path, default=ROOT / "data/raw/zenodo_8032339/networks")
    parser.add_argument("--pilot-rules", type=Path, default=ROOT / "results/g1/rules")
    args = parser.parse_args()
    for name in args.settings:
        store, env = Store(args.folder), get_setting(name).make_env()
        for part in args.parts:
            PARTS[part](store, name, env, args)
    print("done", flush=True)


if __name__ == "__main__":
    main()
