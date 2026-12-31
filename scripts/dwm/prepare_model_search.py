"""Inputs of the rule searches in one estimated model: model file, problem card and search configuration per data set.

The records and the estimator are those of ``fixed_rules_study.py`` (logging policy ``mixture``, damage states recorded). As a
check, the rule that the arm ``single`` selected there is simulated in the estimated model again; its cost must be equal.
The card is the card of the setting with the numbers of the deterioration model replaced by the estimated ones.

    python scripts/dwm/prepare_model_search.py --out runs/dwm_search/inputs
"""
import argparse
import difflib
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from evoim.dwm.backend import tune_expert  # noqa: E402
from evoim.dwm.hidden import generate, learn_states  # noqa: E402
from evoim.envs.learned import EnsembleEnv, point_env  # noqa: E402
from evoim.evaluator import Rule  # noqa: E402
from evoim.program import load_program  # noqa: E402
from evoim.prompts import problem_card  # noqa: E402
from evoim.settings import get_setting  # noqa: E402
from scripts.dwm.fixed_rules_study import SCORE_EPISODES, costs  # noqa: E402
from scripts.dwm.prepare_runs import learned_card  # noqa: E402
from scripts.dwm.structures import structures  # noqa: E402

FIXED = ROOT / "results/dwm/fixed_rules_S.jsonl"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--settings", nargs="+", default=["owf_1", "struct_uc_5"])
    parser.add_argument("--sizes", nargs="+", type=int, default=[100, 1000, 10000])
    parser.add_argument("--data-seed", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    fixed = {(r["setting"], r["histories"], r["seed"]): r for r in map(json.loads, FIXED.open()) if r["policy"] == "mixture"}
    base = yaml.safe_load((ROOT / "configs/search.yaml").read_text())
    for name in args.settings:
        s = get_setting(name)
        for size in args.sizes:
            model = learn_states(name, generate(name, "mixture", size, args.data_seed), args.data_seed, members=0)
            env = point_env(model)
            old = fixed[name, size, args.data_seed]
            row = next(r for r in old["results"] if (r["arm"], r["kind"]) == ("single", "rule"))
            again = costs(Rule(load_program(structures(s)[row["structure"]]), row["constants"]), [env], SCORE_EPISODES, "score")[0]
            assert abs(again - row["model_mean"]) < 1e-6 * again, (name, size, again, row["model_mean"])
            assert model.about["smoothing"] == old["model"]["smoothing"], (model.about, old["model"])
            model.about.update(policy="mixture", data_seed=args.data_seed,
                               expert=tune_expert(s, EnsembleEnv([env], 0.0), 0.0))
            folder = args.out.resolve() / f"{name}_n{size}_d{args.data_seed}"
            folder.mkdir(parents=True, exist_ok=True)
            model.save(folder / "model.npz")
            card = learned_card(model).split("\nSource of the deterioration model")[0]
            (folder / "card.txt").write_text(card + "\n")
            small = {**base["profiles"]["small"], "backend": "scripts.dwm.point_backend", "card_file": str(folder / "card.txt")}
            small["evaluation"] = {**small["evaluation"], "ensemble": str(folder / "model.npz")}
            (folder / "search.yaml").write_text(yaml.safe_dump({"common": base["common"], "profiles": {"small": small}}, sort_keys=False))
            print(f"{name} n={size}: fixed rule {row['structure']} costs {again:.4f} in the model, as in the fixed-rule study; "
                  f"expert heuristic {model.about['expert']} (published {s.expert_constants})")
            true = problem_card(name, s.discount, s.horizon).splitlines()
            print("\n".join(x for x in difflib.unified_diff(true, card.splitlines(), "true", "estimated", lineterm="", n=0)), flush=True)


if __name__ == "__main__":
    main()
