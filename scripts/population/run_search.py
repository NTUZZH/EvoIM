"""One search on the population of training systems; the same command continues a stopped run.

    python scripts/population/run_search.py --fields cost --seed 1 --engine scripts/population/sonnet.yaml --calls 100
"""
import argparse
import json
import logging
import os
import signal
import sys

import yaml

from setup import OUT, RUNS, card, options

from evoim.llm import EngineConfig
from evoim.loop import SearchRun, make_config, run_name
from evoim.population import search  # noqa: F401  (describes the fields of the population for the prompts)

EXIT_CODES = {"finished": 0, "stopped": 3, "engine_error": 4, "cost_cap": 5, "evaluator_error": 6}


def configuration(a):
    path = OUT / f"card_{a.fields}.txt"
    text = card(a.fields)
    if not path.exists():
        path.write_text(text)
    assert path.read_text() == text, "the card has changed after the first launch"
    budget = {} if a.evaluations is None else {"starts": a.starts, "evaluations": a.evaluations}
    search = dict(profile=a.profile, calls=a.calls, requests_in_flight=a.requests, workers=a.workers, card_file=str(path),
                  max_prompt_chars=26000, feedback_groups=["breakdown", "actions", "heuristic", "tail"],
                  archive=dict(capacity=60, islands=4, exploit=0.7, second_parent=0.5, migration_interval=40),
                  tasks=dict(new=0.35, edit=0.50, simplify=0.15), backend="evoim.population.search",
                  evaluation=options(a.fields, **budget))
    return make_config(f"population_{a.fields}", a.seed, "full", search), EngineConfig(**yaml.safe_load(open(a.engine)))


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--fields", choices=("cost", "raw", "belief"), required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--engine", required=True)
    p.add_argument("--calls", type=int, required=True)
    p.add_argument("--profile", default="population")
    p.add_argument("--starts", type=int, default=2)
    p.add_argument("--evaluations", type=int)
    p.add_argument("--requests", type=int, default=2)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--runs", default=str(RUNS))
    a = p.parse_args()
    config, engine = configuration(a)
    from pathlib import Path
    folder = Path(a.runs) / run_name(config, engine)
    folder.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S",
                        handlers=[logging.StreamHandler(), logging.FileHandler(folder / "log.txt")])
    for name in ("httpx", "httpx2"):
        logging.getLogger(name).setLevel(logging.WARNING)
    (folder / "STOP").unlink(missing_ok=True)
    run = SearchRun(config, engine, folder)

    def on_signal(number, frame):
        if run.stopping:
            os._exit(130)
        run.request_stop()

    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)
    summary = run.run()
    print(json.dumps({k: v for k, v in summary.items() if k != "front"}, indent=1))
    return EXIT_CODES[summary["status"]]


if __name__ == "__main__":
    sys.exit(main())
