"""Helpers for the tests of the search loop.

``describe`` and ``evaluate`` form an evaluator without a simulator; its result is a fixed function of the program.
"""
import os
import time
import zlib

from evoim.llm import EngineConfig
from evoim.loop import SearchRun, make_config, read_calls
from evoim.program import ProgramError, load_program

INITIAL = [
    ("expert_heuristic", 'PARAMS = {"m": (2, 1, 5, "int")}\n\ndef policy(assets, system, t, memory, c):\n'
                         '    pf = assets["pf"]\n    return np.where(top(pf, c["m"]), INSPECT, NO_ACTION), pf\n'),
    ("no_action", 'PARAMS = {}\n\ndef policy(assets, system, t, memory, c):\n'
                  '    pf = assets["pf"]\n    return np.full(pf.shape, NO_ACTION), pf\n'),
]


def describe(spec):
    return {"family": "struct_uc", "n": 5, "horizon": 30, "discount": 0.95, "actions": [0, 1, 2],
            "asset_fields": ["pf", "last_outcome", "importance", "steps_since_inspection"],
            "system_fields": {"n": "scalar", "steps_left": "scalar", "pf_sys": "array"},
            "initial_programs": INITIAL}


def evaluate(spec, task):
    options = spec["options"]
    if options.get("delay"):
        time.sleep(options["delay"])
    if options.get("broken_while") and os.path.exists(options["broken_while"]):
        raise RuntimeError("the simulator is broken")
    program = load_program(task["program"])
    if not program.asset_fields <= {"pf", "last_outcome", "importance", "steps_since_inspection"}:
        raise ProgramError("runtime", "assets has no such entry")
    if "t - t" in task["program"]:
        raise ProgramError("output", "action contains values that are not finite (nan or inf)")
    code = zlib.crc32(program.source.encode())
    cost = 40.0 + code % 6000 / 100.0
    constants = program.constants
    if spec["tuner"]:
        constants = {k: p.from_unit((code % 97) / 96) for k, p in program.params.items()}
    return {"valid": True, "score": 60.0 / cost, "stage": 3, "stage1_cost": cost * 1.1, "stage3_cost": cost,
            "stage3_se": 0.5, "constants_after": constants, "complexity": program.complexity,
            "logic_lines": program.logic_lines, "inspection_intensity": code % 11 / 10,
            "tuner_evaluations": 10 if spec["tuner"] else 0, "cost_parts": {"inspection": 1.0, "risk": cost - 1.0},
            "feedback_text": f"COST per episode: {cost}\ngroups {sorted(spec['feedback_groups'])}", "heuristic_cost": 60.0}


# ---------------------------------------------------------------- runs
def config(calls=30, seed=1, variant="full", **options):
    options = {"backend": "loop_stub", "workers": 1, "requests_in_flight": 1, "pack": False, "calls": calls,
               "archive": {"migration_interval": 10}, **options}
    return make_config("struct_uc_5", seed, variant, options)


def engine(**changes):
    return EngineConfig("scripted", **{"kind": "scripted", "fault_rate": 0.3, **changes})


def search(path, cfg=None, eng=None, client=None, **run_options):
    run = SearchRun(cfg or config(), eng or engine(), path, client=client)
    return run, run.run(**run_options)


def comparable(path):
    drop = {"wall_seconds", "cpu_seconds", "llm_seconds"}
    return [{k: v for k, v in r.items() if k not in drop} for r in read_calls(path)]
