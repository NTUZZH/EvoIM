"""Run folders of the search baselines, in the layout of the main search (``evoim/loop.py``).

A folder holds ``run.json`` (configuration), ``calls.jsonl`` (one record per evaluated program, packed at the end),
``summary.json`` and ``rules/`` with the cost-complexity front. The records have the fields of the main search, so
``evoim.loop.read_calls`` and every analysis built on it also read the baselines. ``iteration`` is the position on
the common budget axis: the number of structures for the genetic programming search and the number of engine calls
for the frameworks. Costs are those of the score stream, never of the test stream.
"""
from __future__ import annotations

import fcntl
import gzip
import json
import shutil
import time
from pathlib import Path

import numpy as np

from evoim.archive import Program, cost_complexity_front, reported_rule, structure_key
from evoim.loop import _brief, _git_state, _Lines, _plain, _source_hash, _versions, _write_json

RECORD = {
    "run_id": "", "setting": "", "search_seed": 0, "iteration": 0, "program_id": "", "kind": "new", "task": "",
    "island": 0, "parent_ids": [], "repair_of": "", "engine": "", "prompt_tokens": 0, "response_tokens": 0,
    "finish_reason": "", "usd": 0.0, "llm_seconds": 0.0, "attempts": 0, "reason": "", "program_text": "",
    "valid": False, "violation": "", "violation_kind": "", "duplicate_of": "", "changed_lines": None,
    "declared_numbers": 0, "constants_before": {}, "constants_after": {}, "tuner_evaluations": 0,
    "stage1_cost": None, "stage3_cost": None, "stage3_se": None, "score": None, "cost_parts": {},
    "complexity": None, "logic_lines": None, "inspection_intensity": None, "feedback_text": "", "evaluation": {},
    "wall_seconds": 0.0, "cpu_seconds": 0.0, "archive": "",
}
NO_ENGINE = "none"
TOTALS = ("prompt_tokens", "response_tokens", "usd", "llm_seconds", "tuner_evaluations")


class BaselineRun:
    """Records and summary of one baseline run.

    ``resume`` keeps the records of an interrupted run in ``earlier``; the caller decides how to use them. Without
    it an unfinished folder is renamed, so that nothing is overwritten.
    """

    def __init__(self, folder, setting: str, seed: int, variant: str, profile: str, budget: int, config: dict,
                 engine: dict | None = None, resume: bool = False):
        self.dir = Path(folder)
        engine = engine or {"name": NO_ENGINE}
        self.setting, self.seed, self.variant, self.engine, self.budget = setting, seed, variant, engine["name"], budget
        self.run_id = f"{setting}__{profile}__{variant}__{self.engine}__s{seed}"
        header = {"run_id": self.run_id, "setting": setting, "search_seed": seed, "variant": variant,
                  "budget": budget,
                  "config": {"initial_files": [], "profile": profile, **json.loads(json.dumps(_plain(config)))},
                  "engine": json.loads(json.dumps(_plain(engine)))}
        path = self.dir / "run.json"
        self._claim()
        if path.exists():
            old = json.loads(path.read_text())
            changed = [k for k in header if old.get(k) != header[k]]
            if resume and changed:
                raise ValueError(f"the run was started with other values of {changed}; use a new run folder")
            if not resume:
                number = 1
                while (target := self.dir.with_name(f"{self.dir.name}.unfinished{number}")).exists():
                    number += 1
                self.dir.rename(target)
                self._claim()
        if not path.exists():
            _write_json(path, {**header, "source_hash": _source_hash(), "git": _git_state(), "versions": _versions(),
                               "started": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
        self.lines = _Lines(self.dir / "calls.jsonl")              # removes an incomplete last line
        self.earlier: list[dict] = self.lines.read()
        self.programs: list[Program] = []
        self.count = {"valid": 0, "invalid": 0, "duplicates": 0, "repairs": 0}
        self.totals = dict.fromkeys(TOTALS, 0)
        self.totals.update(evaluation_wall_seconds=0.0, evaluation_cpu_seconds=0.0, simulated_episodes=0)
        self.progress: list[tuple[int, float]] = []        # (iteration, best cost) at every improvement
        self.start = time.perf_counter()

    def _claim(self) -> None:
        """Locks the folder for this process until its end."""
        self.dir.mkdir(parents=True, exist_ok=True)
        self.lock = open(self.dir / "lock", "w")
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"another process works on {self.dir.name}") from None

    @staticmethod
    def finished(folder) -> dict | None:
        """Summary of a run that is complete, or None."""
        path = Path(folder) / "summary.json"
        summary = json.loads(path.read_text()) if path.exists() else {}
        return summary if summary.get("status") == "finished" else None

    def record(self, **values) -> dict:
        unknown = set(values) - set(RECORD)
        if unknown:
            raise KeyError(f"unknown fields {sorted(unknown)}")
        return {**json.loads(json.dumps(RECORD)), "run_id": self.run_id, "setting": self.setting,
                "search_seed": self.seed, "engine": self.engine if self.engine != NO_ENGINE else "", **values}

    def add(self, record: dict, write: bool = True) -> Program | None:
        """Counts a record, writes it and returns the rule when it has a score."""
        initial = record["iteration"] == 0
        self.count["duplicates"] += bool(record["duplicate_of"])
        if not initial:
            self.count["valid" if record["valid"] else "invalid"] += 1
        for name in TOTALS:
            self.totals[name] += record[name] or 0
        self.totals["evaluation_wall_seconds"] += record["wall_seconds"]
        self.totals["evaluation_cpu_seconds"] += record["cpu_seconds"]
        self.totals["simulated_episodes"] += record["evaluation"].get("simulated_episodes") or 0
        if write:
            self.lines.append(record)
        if not record["valid"] or record["stage3_cost"] is None or record["duplicate_of"]:
            return None
        program = Program(
            id=record["program_id"], text=record["program_text"], constants=record["constants_after"],
            score=record["score"], cost=record["stage3_cost"], cost_se=record["stage3_se"] or 0.0,
            complexity=record["complexity"], intensity=record["inspection_intensity"] or 0.0,
            structure=structure_key(record["program_text"]), cost_parts=record["cost_parts"],
            order=len(self.programs) + 1)
        if not self.programs or program.cost < min(p.cost for p in self.programs):
            self.progress.append((record["iteration"], program.cost))
        self.programs.append(program)
        return program

    def close(self, status: str, used: int, message: str = "", **more) -> dict:
        """Writes the summary and the rules of the front and packs the log of a finished run."""
        self.lines.close()
        self.lock.close()
        found = self.programs
        written = [p.cost for p in found if not p.id.startswith("initial_")]
        front = cost_complexity_front(found)
        summary = {
            "run_id": self.run_id, "setting": self.setting, "search_seed": self.seed, "variant": self.variant,
            "engine": self.engine, "status": status, "message": message, "calls": used, "budget": self.budget,
            **self.count, **self.totals, "run_seconds": time.perf_counter() - self.start,
            "median_cost": float(np.median(written)) if written else None,
            "best": _brief(min(found, key=lambda p: (p.cost, p.complexity), default=None)),
            "reported": _brief(reported_rule(found)), "front": [_brief(p) for p in front],
            "progress": self.progress, **more,
        }
        rules = self.dir / "rules"
        rules.mkdir(exist_ok=True)
        for old in rules.glob("*.py"):
            old.unlink()
        for p in front:
            (rules / f"{p.id}.py").write_text(
                f"# setting {self.setting}, search cost {p.cost:.6g} (standard error {p.cost_se:.2g}), "
                f"complexity {p.complexity}\n{p.text}")
        _write_json(self.dir / "summary.json", summary)
        if status == "finished":
            pack(self.dir / "calls.jsonl")
        return summary


def pack(path: Path) -> None:
    """Replaces a log by its compressed form."""
    if path.exists():
        with open(path, "rb") as source, gzip.open(path.with_suffix(".tmp"), "wb", compresslevel=6) as target:
            shutil.copyfileobj(source, target)
        path.with_suffix(".tmp").rename(path.with_name(path.name + ".gz"))
        path.unlink()


def fill(record: dict, result: dict) -> dict:
    """Copies the report of the evaluator into a record, as the main search does."""
    record.update({k: _plain(v) for k, v in result.items() if k in record})
    record["evaluation"] = {k: _plain(v) for k, v in result.items() if k not in record}
    return record


def simulated_episodes(spec: dict, task: dict, result: dict) -> int:
    """Episodes that the cascade simulated for one structure: screening, tuning, final comparison and score.

    The final comparison after the tuning is part of ``tuner_episodes``. The small blocks of the test that episodes
    do not influence each other are not counted.
    """
    from evoim.backend import budget
    from evoim.program import load_program
    b = budget(spec, task["initial"])
    inherited = load_program(task["program"]).clean_constants(task["parent_constants"])
    screens = 1 + (b.starts > 0 and inherited != result["constants_before"])
    if result["stage"] < 3:
        return b.stage1_episodes * (screens + 1)
    return b.stage1_episodes * (screens + (result["tuner_evaluations"] > 0)) + result["tuner_episodes"] + b.score_episodes
