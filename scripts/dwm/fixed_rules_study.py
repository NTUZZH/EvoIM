"""Rules selected in learned models, compared with rules selected in the true simulator, without a language model.

For one data set (setting, logging policy, number of histories, data seed) the script

1. fits the ensemble (``evoim/dwm/hidden.py``);
2. evaluates 36 fixed structures with 24 quasi-random sets of constants each in all members;
3. for every selection arm, tunes the five best structures with 72 more evaluations and takes the rule with the
   lowest score on fresh episodes of the learned models. Arms: ``single`` (one model fitted to all histories), the
   ensemble with kappa = 0, 1 and 2, and ``fitted1``: kappa = 1 with the beliefs of the fitted model in all members;
4. simulates the selected rules in the true system on episodes of the score stream that no selection uses (the
   reference and the searches in the true simulator select on the first episodes of this stream), once with the true beliefs and once with the
   beliefs of the learned model, which is what an owner with records only can compute;
5. does steps 3 and 4 for the expert heuristic with its two constants enumerated in the learned models.

``--reference`` runs steps 2 to 4 in the true simulator instead. Every data set is one line of the output file;
data sets that are in the file already are skipped. Use one output file per variant.

    python scripts/dwm/fixed_rules_study.py --settings owf_1 --reference --seeds 10 --out results/dwm/fixed_reference.jsonl
    python scripts/dwm/fixed_rules_study.py --settings owf_1 --out results/dwm/fixed_rules.jsonl
"""
import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from scipy.stats import qmc

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from evoim.dwm.hidden import POLICIES, generate, learn_states  # noqa: E402
from evoim.dwm.outcomes import learn_outcomes  # noqa: E402
from evoim.envs.learned import DeployedEnv, EnsembleEnv, member_envs, pessimistic, point_env  # noqa: E402
from evoim.evaluator import Rule, evaluate, standard_error  # noqa: E402
from evoim.program import load_program  # noqa: E402
from evoim.settings import get_setting  # noqa: E402
from evoim.tuner import tune  # noqa: E402
from scripts.dwm.structures import structures  # noqa: E402

SIZES = (30, 100, 300, 1000, 3000, 10000)
ARMS = ("single", "0", "1", "2", "fitted1")
DESIGN, KEPT, EVALUATIONS = 24, 5, 72
EPISODES, FINAL_EPISODES, SCORE_EPISODES, TEST_EPISODES = 200, 1000, 2000, 10_000
TEST_FIRST = 100_000                                  # true costs use episodes that no selection has seen


def costs(rule, envs, episodes, stream):
    """Mean cost of a rule in each environment, in one simulation with common random numbers."""
    env = EnsembleEnv(envs, 0.0)
    value = np.zeros(len(envs))
    block = max(1, 20_000 // env.n)
    for first in range(0, episodes, block):
        size = min(block, episodes - first)
        evaluate(rule, None, env, size, stream, first)
        value += env.costs.sum(1)
    return value / episodes


class Selection:
    """Selection of a rule from the fixed set in a list of environments."""

    def __init__(self, setting, seed, only=(), episodes=EPISODES):
        self.programs = {name: load_program(text) for name, text in structures(setting).items() if not only or name in only}
        if not self.programs:
            raise ValueError(f"none of the structures {only} exists in {setting.name}")
        self.seed, self.episodes = seed, episodes
        self.points = {}
        for j, (name, p) in enumerate(self.programs.items()):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                units = qmc.Sobol(len(p.params), seed=1000 * seed + j).random(DESIGN - 1)
            self.points[name] = [p.clean_constants()] + [
                {k: q.from_unit(u) for (k, q), u in zip(p.params.items(), x)} for x in units]

    def design(self, envs):
        """Costs (structures, points, environments) of the quasi-random constants."""
        out = []
        for name, p in self.programs.items():
            rule = Rule(p)
            rows = []
            for constants in self.points[name]:
                rule.constants = constants
                rows.append(costs(rule, envs, self.episodes, "search"))
            out.append(rows)
        return np.array(out)

    def select(self, table, envs, kappa):
        """Tune the best structures of the design and return the rule with the lowest score on fresh episodes."""
        score = table.mean(-1) + (kappa * table.std(-1, ddof=1) if kappa else 0.0)
        names, best = list(self.programs), None
        env = envs[0] if len(envs) == 1 else EnsembleEnv(envs, kappa)
        for j in np.argsort(score.min(1), kind="stable")[:KEPT]:
            p = self.programs[names[j]]
            starts = [self.points[names[j]][i] for i in np.argsort(score[j], kind="stable")[:2]]
            tuned = tune(p, env, starts, 1, EVALUATIONS, self.episodes, seed=self.seed, design_share=0.0,
                         final_episodes=FINAL_EPISODES)
            members = costs(Rule(p, tuned.constants), envs, SCORE_EPISODES, "score")
            value = pessimistic(members, kappa)
            if best is None or value[0] < best["model_score"]:
                best = {"structure": names[j], "constants": tuned.constants, "model_score": value[0],
                        "model_mean": value[1], "model_sd": value[2]}
        return best


def heuristic_table(setting, envs):
    """Costs of the expert heuristic for every interval and count, ``[(constants, costs per environment)]``."""
    rule, out = Rule(load_program(setting.heuristic)), []
    for interval in range(1, setting.horizon + 1):
        for count in range(1, setting.n + 1):
            rule.constants = {"interval": interval, "count": count}
            out.append((rule.constants, costs(rule, envs, EPISODES, "search")))
    return out


def best_heuristic(table, kappa):
    """Expert heuristic with the interval and count that are best in the learned models."""
    constants, value = min(((c, pessimistic(v, kappa)) for c, v in table), key=lambda x: x[1][0])
    return {"structure": "expert", "constants": constants, "model_score": value[0], "model_mean": value[1],
            "model_sd": value[2]}


def true_costs(setting, choice, belief_env=None):
    """``true_costs_of`` for a rule of this study."""
    program = setting.heuristic if choice["structure"] == "expert" else structures(setting)[choice["structure"]]
    return true_costs_of(setting, program, choice["constants"], belief_env)


def true_costs_of(setting, program, constants, belief_env=None):
    """True cost with the true beliefs and, with ``belief_env``, with the beliefs of the learned model."""
    env = setting.make_env()
    a = evaluate(program, constants, env, TEST_EPISODES, "score", TEST_FIRST).cost
    out = {"true_cost": float(a.mean()), "true_se": standard_error(a)}
    if belief_env is not None:
        b = evaluate(program, constants, DeployedEnv(env, belief_env), TEST_EPISODES, "score", TEST_FIRST).cost
        out.update(deployed_cost=float(b.mean()), deployed_se=standard_error(b),
                   difference_se=standard_error(b - a))
    return out


def one_data_set(setting, policy, size, seed, arms, variant, only=()):
    """All selections for one data set."""
    begin, cpu = time.perf_counter(), time.process_time()
    learn = learn_states if variant == "S" else learn_outcomes
    ensemble = learn(setting.name, generate(setting.name, policy, size, seed), seed)
    fit = time.process_time() - cpu
    point, groups, tested = point_env(ensemble), {}, {}
    chooser, rows = Selection(setting, seed, only), []
    for arm in arms:
        name, kappa = {"single": ("point", 0.0), "fitted1": ("fitted", 1.0)}.get(arm) or ("own", float(arm))
        if name not in groups:
            envs = [point] if name == "point" else member_envs(ensemble, fitted_beliefs=name == "fitted")
            groups[name] = envs, chooser.design(envs), heuristic_table(setting, envs)
        envs, design, heuristics = groups[name]
        for kind, choice in (("rule", chooser.select(design, envs, kappa)), ("expert", best_heuristic(heuristics, kappa))):
            key = choice["structure"], tuple(choice["constants"].items())
            if key not in tested:
                tested[key] = true_costs(setting, choice, point)
            rows.append({"arm": arm, "kind": kind, **choice, **tested[key]})
    return {"setting": setting.name, "policy": policy, "histories": size, "seed": seed, "variant": variant,
            "results": rows, "model": ensemble.about, "fit_cpu_seconds": fit, "wall_seconds": time.perf_counter() - begin,
            "cpu_seconds": time.process_time() - cpu}


def reference(setting, seed, only=()):
    """The same selection in the true simulator."""
    begin, cpu = time.perf_counter(), time.process_time()
    env = setting.make_env()
    chooser = Selection(setting, seed, only)
    choice = chooser.select(chooser.design([env]), [env], 0.0)
    expert = best_heuristic(heuristic_table(setting, [env]), 0.0)
    published = {"structure": "expert", "constants": dict(setting.expert_constants)}
    return {"setting": setting.name, "policy": "true simulator", "histories": 0, "seed": seed,
            "results": [{"arm": "true", "kind": kind, **c, **true_costs(setting, c)}
                        for kind, c in (("rule", choice), ("expert", expert), ("published expert", published))],
            "wall_seconds": time.perf_counter() - begin, "cpu_seconds": time.process_time() - cpu}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--settings", nargs="+", default=["owf_1", "struct_uc_5", "struct_uc_10"])
    parser.add_argument("--policies", nargs="+", default=list(POLICIES))
    parser.add_argument("--sizes", nargs="+", type=int, default=list(SIZES))
    parser.add_argument("--seeds", type=int, default=5, help="number of data seeds")
    parser.add_argument("--first-seed", type=int, default=1)
    parser.add_argument("--variant", choices=("S", "O"), default="S", help="damage states logged, or outcomes only")
    parser.add_argument("--arms", nargs="+", default=list(ARMS), choices=ARMS)
    parser.add_argument("--structures", nargs="+", default=[], help="use these structures only, for example to tune one "
                        "good structure on many data sets at a small cost")
    parser.add_argument("--reference", action="store_true", help="select in the true simulator")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if args.out.exists():
        done = {(r["setting"], r["policy"], r["histories"], r["seed"]) for r in map(json.loads, args.out.open())}
    seeds = range(args.first_seed, args.first_seed + args.seeds)
    jobs = [(s, "true simulator", 0, k) for k in seeds for s in args.settings] if args.reference else \
        [(s, p, n, k) for k in seeds for p in args.policies for s in args.settings for n in args.sizes]
    with args.out.open("a") as handle:
        for job in jobs:
            if job in done:
                continue
            setting = get_setting(job[0])
            row = reference(setting, job[3], args.structures) if args.reference else \
                one_data_set(setting, *job[1:], args.arms, args.variant, args.structures)
            handle.write(json.dumps(row) + "\n")
            handle.flush()
            print(*job, f"{row['wall_seconds']:.0f} s |",
                  " | ".join(f"{r['arm']} {r['kind']}: model {r.get('model_mean', np.nan):.2f}, true {r['true_cost']:.2f}, "
                             f"deployed {r.get('deployed_cost', np.nan):.2f}" for r in row["results"]), flush=True)


if __name__ == "__main__":
    main()
