r"""Writes the files of rule searches inside learned models: ensembles, problem cards and one search configuration.

One data set is a setting, a logging policy, a number of histories and a data seed. For every data set the script
stores the ensemble with the expert heuristic tuned in it, and a problem card. The card is the one of the setting with
all numbers of the deterioration model replaced by those of the learned model, so that the language model gets no
number of the true simulator. Every data set and kappa becomes a profile of the configuration file.

``campaign.yaml`` lists all searches for ``scripts/campaign.py``. All of them start from the same initial population: the
fixed structures of ``scripts/dwm/structures.py`` with their default constants, next to the usual initial rules. With
``--reference-seeds`` it also holds searches in the true simulator with the same initial population and calls.

    python scripts/dwm/prepare_runs.py --settings owf_1 --policies mixture --sizes 100 1000 --seeds 3 --out results/dwm/runs
    python scripts/campaign.py results/dwm/runs/campaign.yaml --dry-run
    python scripts/run_search.py --setting owf_1 --search results/dwm/runs/search.yaml \
        --profile owf_1_S_mixture_n100_d1_k1 --engine configs/engines/gemma.yaml --runs runs/dwm

The paths in the configuration are relative to the project folder, so searches are started there.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from evoim.dwm.backend import tune_expert  # noqa: E402
from evoim.dwm.hidden import POLICIES, Ensemble, generate, learn_states  # noqa: E402
from evoim.dwm.outcomes import learn_outcomes  # noqa: E402
from evoim.envs.learned import EnsembleEnv, member_envs  # noqa: E402
from evoim.prompts import cards, problem_card  # noqa: E402
from evoim.settings import get_setting  # noqa: E402
from scripts.dwm.structures import structures  # noqa: E402


def failure_course(model, kind: int, horizon: int) -> tuple:
    """Failure belief without any action at the steps 0, 5, 10, ... in the format of ``evoim/prompts/cards.py``."""
    b, out = model.initial[kind], []
    for t in range(horizon + 1):
        if t % 5 == 0:
            out.append((t, float(b[-1])))
        b = b @ model.transition[kind, t] if t < horizon else b
    return tuple(out)


def _swap(text: str, old: str, new: str) -> str:
    if text.count(old) != 1:
        raise ValueError(f"the problem card does not hold the text {old!r} exactly once")
    return text.replace(old, new)


def learned_card(ensemble: Ensemble) -> str:
    """Problem card with the numbers of the model that was fitted to all histories."""
    s, m = get_setting(ensemble.setting), ensemble.point
    text = problem_card(s.name, s.discount, s.horizon)
    low, high = m.detection[:, 0], m.detection[:, -1]
    if s.family == "owf":
        for kind, true in enumerate(cards.PF_OWF):
            text = _swap(text, f"level {kind}: {cards._course(true)}",
                         f"level {kind}: {cards._course(failure_course(m, kind, s.horizon))}")
        text = _swap(text, "from 0.13 (level 0) or 0.06 (level 1) without damage to 0.97 for\na failed level",
                     f"from {low[0]:.2g} (level 0) or {low[1]:.2g} (level 1) without damage to {high[0]:.2g}\n"
                     f"(level 0) or {high[1]:.2g} (level 1) for a failed level")
    else:
        true = cards.PF_STRUCT_C if s.correlated else cards.PF_STRUCT_UC
        text = _swap(text, cards._course(true), cards._course(failure_course(m, 0, s.horizon)))
        text = _swap(text, "from below 0.001 for small damage to 0.93 for a failed component",
                     f"from {low[0]:.1g} for small damage to {high[0]:.2g} for a failed component")
    n = ensemble.about["histories"]
    return text + (f"\nSource of the deterioration model: it was learned from {n} recorded histories of such systems, each over "
                   f"{s.horizon} steps.\nThe numbers above are estimates.")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--settings", nargs="+", default=["owf_1", "struct_uc_5", "struct_uc_10"])
    parser.add_argument("--policies", nargs="+", default=["mixture"], choices=POLICIES)
    parser.add_argument("--sizes", nargs="+", type=int, default=[30, 100, 300, 1000, 3000, 10000])
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--kappas", nargs="+", type=float, default=[1.0])
    parser.add_argument("--variant", choices=("S", "O"), default="S")
    parser.add_argument("--beliefs", choices=("own", "fitted"), default="fitted",
                        help="beliefs that a rule sees in the members: of the member, or of the model of all histories")
    parser.add_argument("--calls", type=int, default=100)
    parser.add_argument("--evaluations", type=int, default=150, help="tuner evaluations per start")
    parser.add_argument("--search-seeds", type=int, nargs="+", default=[1])
    parser.add_argument("--reference-seeds", type=int, nargs="*", default=[], help="searches in the true simulator")
    parser.add_argument("--runs", default="runs/dwm", help="run folder of the searches")
    parser.add_argument("--out", type=Path, required=True, help="folder inside the project")
    args = parser.parse_args()
    folder = args.out.resolve().relative_to(ROOT)
    learn = learn_states if args.variant == "S" else learn_outcomes
    config = yaml.safe_load((ROOT / "configs/search.yaml").read_text())
    path = ROOT / folder / "search.yaml"
    profiles = yaml.safe_load(path.read_text())["profiles"] if path.exists() else {}
    jobs = []
    for setting in args.settings:
        initial = ROOT / folder / "initial" / setting
        initial.mkdir(parents=True, exist_ok=True)
        for name, text in structures(get_setting(setting)).items():
            (initial / f"{name.replace('/', '-')}.py").write_text(text)
        shared = {"settings": [setting], "variants": ["full"], "initial": [f"{folder}/initial/{{setting}}/*.py"]}
        if args.reference_seeds:
            jobs.append({**shared, "seeds": args.reference_seeds, "profile": "small", "calls": args.calls,
                         "search": "configs/search.yaml"})
        for policy in args.policies:
            for seed in range(1, args.seeds + 1):
                logs = generate(setting, policy, max(args.sizes), seed)
                for size in args.sizes:
                    ensemble = learn(setting, logs.first(size), seed)
                    average = EnsembleEnv(member_envs(ensemble, args.beliefs == "fitted"), 0.0)
                    name = f"{args.variant}_{policy}_n{size}_d{seed}"
                    ensemble.about.update(policy=policy, data_seed=seed,
                                          expert=tune_expert(get_setting(setting), average, 0.0))
                    file = folder / f"{setting}_{name}"
                    ensemble.save(ROOT / f"{file}.npz")
                    (ROOT / f"{file}.txt").write_text(learned_card(ensemble) + "\n")
                    for kappa in args.kappas:
                        profiles[f"{setting}_{name}_k{kappa:g}"] = {
                            "calls": args.calls, "backend": "evoim.dwm.backend", "card_file": f"{file}.txt",
                            "feedback_groups": ["breakdown", "actions", "constraints", "heuristic", "tail"],
                            "evaluation": {"ensemble": f"{file}.npz", "kappa": kappa, "evaluations": args.evaluations,
                                           "fitted_beliefs": args.beliefs == "fitted"}}
                        jobs.append({**shared, "seeds": args.search_seeds, "profile": f"{setting}_{name}_k{kappa:g}"})
                    print(f"{file}: expert heuristic {ensemble.about['expert']}, failure without action "
                          f"{failure_course(ensemble.point, 0, get_setting(setting).horizon)[-1][1]:.3f}", flush=True)
    path.write_text("# Searches inside learned deterioration models, written by scripts/dwm/prepare_runs.py\n"
                    + yaml.safe_dump({"common": config["common"], "profiles": profiles}, sort_keys=False, width=110))
    campaign = {"runs": args.runs, "search": f"{folder}/search.yaml", "engine": "configs/engines/gemma.yaml",
                "limits": {"requests": 16, "workers": 4}, "per_run": {"requests": 4, "workers": 1}, "jobs": jobs}
    (ROOT / folder / "campaign.yaml").write_text(
        "# Searches of this data preparation (scripts/dwm/prepare_runs.py), one block per data set\n"
        + yaml.safe_dump(json.loads(json.dumps(campaign)), sort_keys=False, width=110))


if __name__ == "__main__":
    main()
