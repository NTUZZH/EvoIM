"""Reported rules: selection at the end of a run, and the records of the final evaluation.

Selection
    ``select_from_run`` reads the log of a finished run and returns the rule with the lowest complexity among those
    whose cost on the ``score`` stream is within 1% of the lowest cost. The rule is derived from ``calls.jsonl`` and
    must agree with the one in ``summary.json``. The entry ``logic`` holds the logic check that the run stored with the rule
    (None for runs without one).

Records
    ``scripts/final_eval.py`` simulates the test stream and writes one record per rule and setting into
    ``results/final/records/<setting>/``: ``<key>.json`` with the rule, the mean cost, the provenance and the
    comparison of the backends, and ``<key>.npz`` with the cost of every episode. The key is a hash of the
    setting, the kind of policy, the program without comments and its constants, so a rule that two runs find is
    evaluated once. All records of a setting use the same episodes, which makes every comparison between them paired.
    ``Records`` reads them; tables and statistics use nothing else.
"""
from __future__ import annotations

import ast
import hashlib
import json
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import numpy as np

from evoim.checks import select_rule
from evoim.loop import read_calls
from evoim.program import load_program
from evoim.settings import get_setting

RULE, EXPERT, NOTHING = "rule", "expert_heuristic", "no_action"
KINDS = (RULE, EXPERT, NOTHING)


# ------------------------------------------------------------------------------------------ selection
def select_from_run(run_dir, unfinished: bool = False) -> dict:
    """The reported rule of a run: program text with the tuned constants, cost, complexity and provenance."""
    run_dir = Path(run_dir)
    header = json.loads((run_dir / "run.json").read_text())
    summary = json.loads((run_dir / "summary.json").read_text())
    if summary["status"] != "finished" and not unfinished:
        raise ValueError(f"the run {run_dir.name} is not finished ({summary['status']}, {summary['calls']} calls)")
    rules = [{"id": r["program_id"], "cost": r["stage3_cost"], "complexity": r["complexity"], "record": r}
             for r in read_calls(run_dir)
             if r["valid"] and r["stage3_cost"] is not None and not r["duplicate_of"]]
    chosen = select_rule(rules)
    if summary["reported"]["id"] != chosen["id"]:
        raise ValueError(f"{run_dir.name}: the log selects {chosen['id']}, the summary names "
                         f"{summary['reported']['id']}")
    record = chosen["record"]
    program = load_program(record["program_text"]).with_constants(record["constants_after"])
    return {"program": program.render(), "logic": summary["reported"].get("logic"), "setting": header["setting"], "search_cost": record["stage3_cost"],
            "search_se": record["stage3_se"], "best_search_cost": min(r["cost"] for r in rules),
            "source": {"run": header["run_id"], "folder": folder_name(run_dir), "program_id": chosen["id"],
                       "setting": header["setting"], "search_seed": header["search_seed"],
                       "variant": header["variant"], "engine": header["engine"]["name"],
                       "profile": header["config"]["profile"], "calls": summary["calls"],
                       "transferred": bool(header["config"]["initial_files"]),
                       "logic_flags": [f["kind"] for f in (summary["reported"].get("logic") or {}).get("flags", [])]}}


def folder_name(run_dir) -> str:
    """Run folder with the folder above it, which tells runs with the same name in two campaigns apart."""
    return "/".join(Path(run_dir).resolve().parts[-2:])


# ------------------------------------------------------------------------------------------ what is evaluated
@dataclass
class Target:
    """One policy in one setting. ``sources`` says where the rule comes from (runs or entries of a rule file)."""

    setting: str
    kind: str
    program: str
    sources: list = field(default_factory=list)

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"unknown kind {self.kind!r}")
        load_program(self.program)

    @classmethod
    def baseline(cls, setting: str, kind: str) -> "Target":
        s = get_setting(setting)
        return cls(setting, kind, s.heuristic if kind == EXPERT else s.no_action)

    @cached_property
    def key(self) -> str:
        """Identity of the policy: comments, layout, bounds of the constants and provenance do not count."""
        program = load_program(self.program)
        text = ast.unparse(ast.parse(program.source))
        identity = [self.setting, self.kind, text, sorted(program.constants.items())]
        return hashlib.sha256(json.dumps(identity).encode()).hexdigest()[:16]


# ------------------------------------------------------------------------------------------ records
class Records:
    """Records of the final evaluation below one folder, read once."""

    def __init__(self, folder):
        self.folder = Path(folder)
        self.rows = [json.loads(p.read_text()) for p in sorted(self.folder.glob("records/*/*.json"))]

    def __len__(self) -> int:
        return len(self.rows)

    def find(self, setting: str, kind: str | None = None, **source) -> list[dict]:
        """Records of a setting; ``source`` filters by entries of the provenance, for example ``variant="full"``."""
        return [r for r in self.rows if r["setting"] == setting and kind in (None, r["kind"])
                and (not source or any(all(s.get(k) == v for k, v in source.items()) for s in r["sources"]))]

    def baseline(self, setting: str, kind: str = EXPERT) -> dict | None:
        found = self.find(setting, kind)
        return found[0] if found else None

    def cost(self, record: dict) -> np.ndarray:
        """Cost of every episode of a record."""
        with np.load(self.folder / "records" / record["setting"] / f"{record['key']}.npz") as f:
            return f["cost"]

    def runs(self, setting: str, **source) -> list[tuple[dict, dict]]:
        """Pairs (source, record) of all search runs that were evaluated in a setting, one per run."""
        return [(s, r) for s, r in self.entries(setting, **source) if s.get("run")]

    def entries(self, setting: str, **source) -> list[tuple[dict, dict]]:
        """Pairs (source, record) of all rules of a setting, runs and entries of rule files alike."""
        out = [(s, r) for r in self.find(setting, RULE) for s in r["sources"]
               if all(s.get(k) == v for k, v in source.items())]
        return sorted(out, key=lambda pair: (pair[0].get("search_seed", 0), pair[0].get("folder", ""),
                                             pair[0].get("label", "")))
