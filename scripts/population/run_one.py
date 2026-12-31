"""Study 3: search on one test system. The same command continues a stopped run.

    python scripts/population/run_one.py --system pop_test_owf_00 [--calls 400] [--show]
"""
import argparse
import json
import logging
import signal
import sys

import yaml

from one_card import card
from setup import CODE, OUT, PILOT, RULES, RUNS, options, records, systems

from evoim.llm import EngineConfig
from evoim.loop import SearchRun, make_config, run_name
from evoim.population import search, single

p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
p.add_argument("--system", required=True)
p.add_argument("--seed", type=int, default=1)
p.add_argument("--calls", type=int, default=400)
p.add_argument("--engine", default=str(CODE / "configs/engines/gemma.yaml"))
p.add_argument("--requests", type=int, default=3)
p.add_argument("--profile", default="one")
p.add_argument("--evaluations", type=int, default=450)
p.add_argument("--runs", default=str(RUNS / "one"))
p.add_argument("--show", action="store_true")
a = p.parse_args()
system = next(s for s in systems("test") if s.name == a.system)
env = search.make_env(system)
env.idle = single.idle_course(env)
(OUT / "one").mkdir(exist_ok=True)
path, text = OUT / "one" / f"card_{a.system}.txt", card(system, env)
if a.show:
    sys.exit(print(text))
if not path.exists():
    path.write_text(text)
assert path.read_text() == text
tuned = min((r for r in records(PILOT / "per_system.jsonl") if r["system"] == a.system and r["seed"] == 0), key=lambda r: r["search_cost"])
evaluation = {**options("cost", evaluations=a.evaluations), "norms": {a.system: tuned["search_cost"]}, "references": {a.system: [RULES[tuned["rule"]], tuned["constants"]]}}
engine = EngineConfig(**yaml.safe_load(open(a.engine)))
config = make_config(a.system, a.seed, "full", dict(
    profile=a.profile, calls=a.calls, requests_in_flight=a.requests, workers=1, card_file=str(path), max_prompt_chars=19000,
    feedback_groups=["breakdown", "actions", "heuristic", "tail"], tasks=dict(new=0.35, edit=0.50, simplify=0.15), backend="evoim.population.single",
    archive=dict(capacity=60, islands=4, exploit=0.7, second_parent=0.5, migration_interval=40), evaluation=evaluation))
from pathlib import Path  # noqa: E402
folder = Path(a.runs) / run_name(config, engine)
folder.mkdir(parents=True, exist_ok=True)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
for name in ("httpx", "httpx2"):
    logging.getLogger(name).setLevel(logging.WARNING)
run = SearchRun(config, engine, folder)
signal.signal(signal.SIGTERM, lambda *_: run.request_stop())
summary = run.run()
print(json.dumps({k: v for k, v in summary.items() if k != "front"}, indent=1))
sys.exit({"finished": 0, "stopped": 3, "engine_error": 4}.get(summary["status"], 6))
