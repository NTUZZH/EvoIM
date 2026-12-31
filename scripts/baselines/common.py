"""Shared parts of the baseline scripts: the budget of the main search and the exit codes."""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evoim.llm import EngineConfig  # noqa: E402
from evoim.loop import SearchConfig, make_config  # noqa: E402
from evoim.settings import get_setting  # noqa: E402


def add_arguments(parser, engine: bool = False) -> None:
    parser.add_argument("--setting", required=True)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--profile", help="budget profile of configs/search.yaml; default: size class of the setting")
    parser.add_argument("--search", type=Path, default=ROOT / "configs/search.yaml")
    parser.add_argument("--calls", type=int, help="replaces the number of calls or structures of the profile")
    parser.add_argument("--workers", type=int, help="evaluation processes")
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    if engine:
        parser.add_argument("--engine", type=Path, default=ROOT / "configs/engines/gemma.yaml")
        parser.add_argument("--base-url", help="address of the engine, replaces the one of the engine file")
        parser.add_argument("--requests", type=int, help="requests in flight")


def search_config(args, variant: str = "full") -> SearchConfig:
    """The configuration that ``scripts/run_search.py`` builds for the same setting, seed and profile."""
    content = yaml.safe_load(args.search.read_text())
    profile = args.profile or get_setting(args.setting).size_class
    if profile not in content["profiles"]:
        raise SystemExit(f"no profile {profile!r} in {args.search}; available: {sorted(content['profiles'])}")
    options = {**content.get("common", {}), **content["profiles"][profile], "profile": profile}
    for key, value in (("calls", args.calls), ("workers", args.workers),
                       ("requests_in_flight", getattr(args, "requests", None))):
        if value is not None:
            options[key] = value
    return make_config(args.setting, args.seed, variant, options)


def engine_config(args) -> EngineConfig:
    content = yaml.safe_load(args.engine.read_text())
    if args.base_url:
        content["base_url"] = args.base_url
    if content.get("ledger") and not Path(content["ledger"]).is_absolute():
        content["ledger"] = str(ROOT / content["ledger"])
    return EngineConfig(**content)


def start_logging(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S",
                        handlers=[logging.StreamHandler(), logging.FileHandler(folder / "log.txt")])
    for name in ("httpx", "httpx2"):
        logging.getLogger(name).setLevel(logging.WARNING)


def show(summary: dict) -> None:
    best, reported = summary["best"], summary["reported"]
    print(f"{summary['run_id']}: {summary['status']}, {summary['calls']} of {summary['budget']} used, "
          f"{summary['valid']} valid, {summary['run_seconds']:.0f} s")
    for name, rule in (("best", best), ("reported", reported)):
        if rule:
            print(f"  {name}: cost {rule['cost']:.5g} (standard error {rule['cost_se']:.2g}), "
                  f"complexity {rule['complexity']}, score {rule['score']:.4f}")
