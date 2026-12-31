"""Runs one rule search, or continues it when the run folder exists.

    python scripts/run_search.py --setting struct_uc_10 --seed 1 --engine configs/engines/gemma.yaml
    python scripts/run_search.py --setting owf_1_cc --seed 3 --profile ablation --variant no_tuner --engine ...
    python scripts/run_search.py --setting struct_uc_50 --seed 1 --engine ... --initial rules/a.py rules/b.py
    python scripts/run_search.py --setting owf_5 --show-prompt

The same command continues a stopped run. Ctrl-C, SIGTERM or a file named STOP in the run folder end the run after
the candidates in flight; a second signal ends it at once. Nothing is lost in either case: answers that were
received are stored, and a call in flight is repeated.

Exit codes: 0 finished, 3 stopped, 4 engine not available, 5 cost limit reached, 6 evaluator failed.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

from evoim import prompts  # noqa: E402
from evoim.llm import EngineConfig  # noqa: E402
from evoim.loop import VARIANTS, SearchRun, make_config, run_name  # noqa: E402
from evoim.program import NUMPY_FUNCTIONS, load_program  # noqa: E402
from evoim.settings import get_setting  # noqa: E402

EXIT_CODES = {"finished": 0, "stopped": 3, "engine_error": 4, "cost_cap": 5, "evaluator_error": 6}


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--setting", required=True)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--engine", type=Path, default=ROOT / "configs/engines/scripted.yaml")
    p.add_argument("--search", type=Path, default=ROOT / "configs/search.yaml")
    p.add_argument("--profile", help="budget profile; default: size class of the setting")
    p.add_argument("--variant", default="full", choices=sorted(VARIANTS))
    p.add_argument("--calls", type=int, help="replaces the number of calls of the profile")
    p.add_argument("--requests", type=int, help="requests in flight")
    p.add_argument("--workers", type=int, help="evaluation processes")
    p.add_argument("--initial", nargs="*", default=[], help="further programs for the initial population")
    p.add_argument("--base-url", help="address of the engine, replaces the one of the engine file")
    p.add_argument("--runs", type=Path, default=ROOT / "runs")
    p.add_argument("--max-minutes", type=float, help="stop after this time; the run can be continued")
    p.add_argument("--force", action="store_true", help="continue although code or configuration has changed")
    p.add_argument("--show-prompt", action="store_true", help="print a prompt with the expert heuristic as parent")
    return p.parse_args(argv)


def configuration(args):
    setting = get_setting(args.setting)
    content = yaml.safe_load(args.search.read_text())
    profile = args.profile or setting.size_class
    if profile not in content["profiles"]:
        raise SystemExit(f"no profile {profile!r} in {args.search}; available: {sorted(content['profiles'])}")
    options = {**content.get("common", {}), **content["profiles"][profile], "profile": profile}
    for key, value in (("calls", args.calls), ("requests_in_flight", args.requests), ("workers", args.workers)):
        if value is not None:
            options[key] = value
    if args.initial:
        options["initial_files"] = args.initial
    engine = yaml.safe_load(args.engine.read_text())
    if args.base_url:
        engine["base_url"] = args.base_url
    if engine.get("ledger") and not os.path.isabs(engine["ledger"]):
        engine["ledger"] = str(ROOT / engine["ledger"])
    return make_config(args.setting, args.seed, args.variant, options), EngineConfig(**engine)


def show_prompt(config) -> None:
    from evoim import backend
    from evoim.archive import Program
    spec = {"setting": config.setting, "tuner": config.tuner, "feedback_groups": list(config.feedback_groups),
            "options": {**config.evaluation, "evaluations": 24, "starts": 1}}
    about = backend.describe(spec)
    text = load_program(about["initial_programs"][0][1]).render()
    result = backend.evaluate(spec, {"program": text, "parent_constants": None, "seed": 1, "initial": True})
    parent = Program("example", load_program(text).render(result["constants_after"]), result["constants_after"],
                     result["score"], result["stage3_cost"], result["stage3_se"], result["complexity"],
                     result["inspection_intensity"], feedback=result["feedback_text"], cost_parts=result["cost_parts"])
    messages, _ = prompts.build_messages(
        prompts.problem_card(config.setting, about["discount"], about["horizon"]),
        prompts.interface_text(about["n"], about["asset_fields"], about["system_fields"], about["actions"],
                               NUMPY_FUNCTIONS, about["family"], about["has_budget"]),
        "independent" if config.independent else "edit", [] if config.independent else [parent], tuner=config.tuner,
        feedback=bool(config.feedback_groups), breakdown="breakdown" in config.feedback_groups)
    for message in messages:
        print(f"===== {message['role']} ({len(message['content'])} characters)\n{message['content']}\n")


def main(argv=None) -> int:
    args = arguments(argv)
    config, engine = configuration(args)
    if args.show_prompt:
        show_prompt(config)
        return 0
    run_dir = args.runs / run_name(config, engine)
    run_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S",
                        handlers=[logging.StreamHandler(), logging.FileHandler(run_dir / "log.txt")])
    logging.getLogger("httpx2").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    (run_dir / "STOP").unlink(missing_ok=True)
    run = SearchRun(config, engine, run_dir, force=args.force)

    def on_signal(number, frame):
        if run.stopping:
            os._exit(130)
        logging.info("stop requested; the candidates in flight are finished first")
        run.request_stop()

    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)
    summary = run.run(max_seconds=args.max_minutes * 60 if args.max_minutes else None)
    print(json.dumps({k: v for k, v in summary.items() if k != "front"}, indent=1))
    return EXIT_CODES[summary["status"]]


if __name__ == "__main__":
    sys.exit(main())
