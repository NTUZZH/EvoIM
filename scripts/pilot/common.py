"""Shared parts of the scripts that tune the hand-written rules on the population."""
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "results" / "pilot"

from evoim.evaluator import evaluate                                   # noqa: E402
from evoim.population.envs import read_systems, write_systems          # noqa: E402
from evoim.population.rules import EXPLORATORY, RULES                               # noqa: E402
from evoim.population.sample import benchmark, draw                    # noqa: E402
from evoim.program import load_program                                 # noqa: E402

STARTS, EVALUATIONS, TUNE, FINAL, SCORE = 2, 450, 200, 2000, 2000
FRESH = 1_000_000                       # first search episode of the comparison that chooses the reference constants


def systems():
    """The fixed systems; the file is written at the first call and read afterwards."""
    path = OUT / "systems.csv"
    if not path.exists():
        write_systems(path, draw() + benchmark())
    return read_systems(path)


def append(path, record):
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")


def records(path):
    return [json.loads(line) for line in open(path)] if Path(path).exists() else []


class Clock:
    def __enter__(self):
        self.wall, self.cpu = time.perf_counter(), time.process_time()
        return self

    def __exit__(self, *_):
        self.wall, self.cpu = time.perf_counter() - self.wall, time.process_time() - self.cpu
