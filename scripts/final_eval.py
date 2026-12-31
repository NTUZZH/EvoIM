"""Final evaluation of reported rules on the test stream with the official environments.

    python scripts/final_eval.py --runs runs/struct_uc_10__small__full__gemma-4-12b__s*
    python scripts/final_eval.py --rules results/transfer/rules.jsonl --processes 4
    python scripts/final_eval.py --settings struct_uc_10 owf_5 --baselines expert_heuristic no_action
    python scripts/final_eval.py --runs runs/* --dry-run

This is the only script that reads the test stream. For every run it applies the selection rule of
``evoim/final.py`` and simulates the reported rule on the test episodes 0 to 9,999. The expert heuristic of every
setting is evaluated on the same episodes. ``--rules`` takes rules from other procedures (transfer, constant search,
heuristic forms): one JSON object per line with ``setting``, ``program``, ``label`` and any further entries.

Backends
    IMP-MARL: official code, 10,000 episodes. The batched simulator repeats the same episodes with the same random
    numbers; the record keeps the largest difference per episode, and the cost parts come from the simulator.
    IMP-act: official JAX backend in 32-bit precision, as in the published evaluation, for the networks with up to
    ``ROAD_LIMIT`` segments; the simulator runs 10,000 further episodes as a control. For larger networks the
    simulator gives the reported number, and the official backend runs ``--control-episodes`` episodes that must
    agree within three standard errors. ``--roads official`` uses the official backend everywhere.
    The wind farm variant ``_per_level`` and families without an official adapter: simulator only.
    The record names the backend of the reported number.

Expert heuristic
    Actions as in the code of the benchmarks. For IMP-MARL the components are ordered with ``(-pf).argsort()`` on
    the beliefs of the official environment, so components with equal beliefs keep the order of the benchmark.
    For IMP-act the budget selection of the published evaluation script is used.

Protection of the test stream
    A rule is simulated once. A record that exists is not repeated, and a second rule of a run that has a record is
    refused, because a choice between two rules after a look at the test episodes would bias the result.
    ``--force`` overrides both. Every use is written to ``test_stream_log.jsonl`` before the simulation starts.
    ``--rehearsal`` runs the same code on episodes of the score stream that nothing else uses, in another folder.

Interruption
    Finished blocks of episodes are kept, and the same command continues. Ctrl-C, SIGTERM or a file named STOP in
    the output folder end the script after the blocks in work (at most about one minute).

Exit codes: 0 done, 3 stopped, 4 the two backends disagree for a rule, 5 some rules were refused, 6 a rule failed.
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import importlib.util
import json
import math
import os
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from multiprocessing import get_context, parent_process
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from evoim import stats  # noqa: E402
from evoim.envs.base import INSPECT, REPAIR  # noqa: E402
from evoim.evaluator import evaluate, standard_error  # noqa: E402
from evoim.final import EXPERT, KINDS, NOTHING, RULE, Records, Target, select_from_run  # noqa: E402
from evoim.official import OfficialEnv, evaluate_official  # noqa: E402
from evoim.program import load_program  # noqa: E402
from evoim.settings import get_setting  # noqa: E402

EPISODES = 10_000
REHEARSAL = ("score", 1_000_000)          # stream and first episode, used by nothing else
ROAD_LIMIT = 60                           # segments up to which the official backend gives the reported number
CONTROL_EPISODES = 1_000
AGREEMENT = 3.0                           # standard errors
SAME_EPISODE = 1e-6                       # cost difference below which two backends give the same episode
IMP_MARL = ("struct_uc", "struct_c", "owf")
THREADS = {name: "1" for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS")}
JAX = {"JAX_PLATFORMS": "cpu", "XLA_FLAGS": "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"}


# ------------------------------------------------------------------------------------------ plan
def plan(target: Target, episodes: int, control: int, roads: str) -> dict:
    """Backend of the reported number and of the control, each with its number of episodes."""
    s = get_setting(target.setting)
    if s.family in IMP_MARL and s.options.get("accounting", "official") == "official":
        return {"official": episodes, "simulator": episodes}
    if s.family == "road":
        if roads == "official" or (roads == "auto" and s.n <= ROAD_LIMIT):
            return {"official": episodes, "simulator": episodes}
        return {"simulator": episodes, "official": min(control, episodes)}
    return {"simulator": episodes}


def block_size(setting: str, backend: str) -> int:
    """Episodes per block. A block takes at most about one minute; the JAX backend compiles once per block size,
    so its blocks stay below the batch size of ``evoim.evaluator``."""
    s = get_setting(setting)
    if backend == "simulator":
        return 10_000 if s.n <= 60 else 2_500
    if s.family == "road":
        return 1_000 if s.n <= 12 else 250 if s.n <= 60 else 50
    return 1_000 if s.n <= 10 else 250


def blocks(setting: str, backend: str, episodes: int) -> list[tuple[int, int]]:
    size = block_size(setting, backend)
    return [(first, min(size, episodes - first)) for first in range(0, episodes, size)]


def expected_seconds() -> dict:
    """CPU seconds per episode of the official backends from the earlier checks, for the forecast only."""
    out = {}
    for name, seconds in (("impmarl_official_check.csv", lambda r: float(r["official_ms_per_episode"]) / 1e3),
                          ("road_heuristic_check_official.csv",
                           lambda r: float(r["cpu_seconds"]) / float(r["episodes"]))):
        path = ROOT / "results/reference" / name
        if path.exists():
            with path.open(newline="") as handle:
                for row in csv.DictReader(handle):
                    if row.get("rule", row.get("policy")) in ("ranking", "threshold", "expert_heuristic"):
                        out[row["setting"], "official"] = max(seconds(row), out.get((row["setting"], "official"), 0))
    return out


# ------------------------------------------------------------------------------------------ simulation (workers)
_ENVIRONMENTS: dict = {}


def environment(setting: str, backend: str):
    if (setting, backend) not in _ENVIRONMENTS:
        if backend == "simulator":
            env = get_setting(setting).make_env()
        else:
            from evoim.envs.road_official import OfficialRoadEnv
            env = OfficialRoadEnv(setting)
        _ENVIRONMENTS[setting, backend] = env
    return _ENVIRONMENTS[setting, backend]


def benchmark_expert(setting: str, episodes: int, stream: str, first: int, draws: str = "stream") -> np.ndarray:
    """Expert heuristic of IMP-MARL in the official environment with the action selection of the benchmark code
    (``heuristics_intervals_struct.py`` and ``heuristics_interval_owf.py``, method ``episode``)."""
    constants, env = get_setting(setting).expert_constants, OfficialEnv(setting, draws)
    cost = np.zeros(episodes)
    for e in range(episodes):
        env.reset(1, stream, first + e)
        while not env.done:
            action = np.zeros(env.n, dtype=np.int64)
            if env.t % constants["interval"] == 0 and env.t > 0:
                action[(-env._belief()[:, -1]).argsort()[:constants["count"]]] = INSPECT
            action[env._outcome == 1] = REPAIR
            cost[e] += env.step(action[None])["total"][0]
    return cost


def road_script():
    """Module ``scripts/road/heuristic_check.py``, which holds the budget selection of the published evaluation."""
    if "heuristic_check" not in sys.modules:
        spec = importlib.util.spec_from_file_location("heuristic_check", ROOT / "scripts/road/heuristic_check.py")
        sys.modules["heuristic_check"] = module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return sys.modules["heuristic_check"]


def road_expert(env, episodes: int, stream: str, first: int) -> tuple[np.ndarray, dict]:
    decide, costs = road_script().official_selection, []
    env.reset(episodes, stream, first)
    while not env.done:
        costs.append(env.step(decide(env), dispatcher=False))
    parts = {name: sum(c[name] for c in costs) for name in costs[0]}
    return sum(parts.values()), {name: float(x.mean()) for name, x in parts.items()}


def simulate(setting: str, kind: str, program: str, backend: str, stream: str, first: int, count: int) -> dict:
    """One block of episodes: costs, mean cost parts where the backend has them, CPU and wall time."""
    cpu, wall = time.process_time(), time.perf_counter()
    family, parts, actions = get_setting(setting).family, {}, {}
    if family == "road" and kind == EXPERT:
        cost, parts = road_expert(environment(setting, backend), count, stream, first)
    elif backend == "official" and family in IMP_MARL:
        if kind == EXPERT:
            cost = benchmark_expert(setting, count, stream, first)
        else:
            result = evaluate_official(program, None, setting, count, stream, first)
            cost, actions = result.cost, {"inspections": result.inspections, "repairs": result.repairs}
    else:
        result = evaluate(program, None, environment(setting, backend), count, stream, first)
        cost, parts = result.cost, result.parts
    return {"cost": cost, "parts": parts, "actions": actions, "cpu": time.process_time() - cpu,
            "wall": time.perf_counter() - wall}


def prepare_worker() -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)            # the main process decides when to end
    threading.Thread(target=end_with_parent, daemon=True).start()


def end_with_parent() -> None:
    """Without this a worker stays in memory for ever when the main process is killed."""
    parent_process().join()
    os._exit(1)


# ------------------------------------------------------------------------------------------ files
def write_json(path: Path, content: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(content, indent=1, ensure_ascii=False) + "\n")
    os.replace(temporary, path)


def write_arrays(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    os.replace(temporary, path)


def commit() -> str:
    done = subprocess.run(["git", "-C", str(ROOT), "describe", "--always", "--dirty"], capture_output=True, text=True)
    return done.stdout.strip()


def summarize(target: Target, stages: dict, data: dict, stream: str, first: int) -> tuple[dict, dict]:
    """Record and arrays of a finished target. ``data[backend]`` holds the joined blocks."""
    s, (main, *others) = get_setting(target.setting), list(stages)
    program = load_program(target.program)
    cost = data[main]["cost"]
    mean = stats.estimate(cost)
    record = {
        "key": target.key, "setting": target.setting, "family": s.family, "n": s.n, "kind": target.kind,
        "sources": target.sources, "program": target.program, "constants": program.constants,
        "complexity": program.complexity, "logic_lines": program.logic_lines, "backend": main, "stream": stream,
        "first": first, "episodes": cost.size, "mean": mean.value, "se": mean.se, "low": mean.low, "high": mean.high,
        "episode_sd": float(cost.std(ddof=1)), "parts": data[main]["parts"], "control": None,
        "cpu_seconds": {b: round(data[b]["cpu"], 2) for b in stages}, "agrees": None}
    for backend in others:
        control = data[backend]["cost"]
        entry = {"backend": backend, "episodes": control.size, "mean": float(control.mean()),
                 "se": standard_error(control)}
        if s.family in IMP_MARL:                                       # same episodes, same random numbers
            gap = cost - control
            differ = int((np.abs(gap) > SAME_EPISODE).sum())
            gap_se = standard_error(gap)
            entry.update(random_numbers="same", largest_difference=float(np.abs(gap).max()),
                         episodes_that_differ=differ, difference=float(gap.mean()), difference_se=gap_se)
            if target.kind != EXPERT:                                  # its order of equal components differs
                record["agrees"] = bool(differ == 0 or abs(gap.mean()) <= AGREEMENT * gap_se)
            record["parts"] = data[backend]["parts"]
        else:
            z = (cost.mean() - control.mean()) / math.hypot(mean.se, entry["se"])
            entry.update(random_numbers="independent", z=float(z))
            record["agrees"] = bool(abs(z) <= AGREEMENT)
        record["control"] = entry
    return record, {"cost": cost, **data[main]["actions"]}


# ------------------------------------------------------------------------------------------ the evaluation
class FinalEvaluation:
    """Evaluates targets block by block and keeps the records, the log and the rules against a second look."""

    def __init__(self, folder: Path, stream="test", first=0, episodes=EPISODES, control=CONTROL_EPISODES,
                 roads="auto", processes=4, force=False):
        self.folder, self.stream, self.first, self.episodes = Path(folder), stream, first, episodes
        self.control, self.roads, self.processes, self.force = control, roads, processes, force
        self.records = Records(self.folder)
        self.refused: list[str] = []
        self.failed: dict[str, str] = {}
        self.stopping = False
        self.speed: dict = {}                              # (setting, backend) -> CPU seconds per episode

    # ---------------------------------------------------------------- choice of the work
    def _path(self, target: Target, suffix: str) -> Path:
        return self.folder / "records" / target.setting / f"{target.key}{suffix}"

    def admit(self, targets: list[Target]) -> list[Target]:
        """Targets that need a simulation. Equal rules are merged; second looks are refused."""
        merged: dict[tuple, Target] = {}
        for target in targets:
            known = merged.setdefault((target.setting, target.key), target)
            known.sources += [s for s in target.sources if s not in known.sources]
        out = []
        for target in merged.values():
            for source in [s for s in target.sources if s.get("run")]:
                other = [r for r in self.records.find(target.setting, RULE, run=source["run"], folder=source["folder"])
                         if r["key"] != target.key]
                if other and not self.force:
                    self.refused.append(f"{target.setting}: the run {source['folder']} has the record {other[0]['key']} of "
                                        f"another rule; a second rule needs --force")
                    target.sources.remove(source)
                for record in other if self.force else ():
                    record["sources"] = [s for s in record["sources"]
                                         if (s.get("run"), s.get("folder")) != (source["run"], source["folder"])]
                    write_json(self._record_path(record), record)
            if target.kind == RULE and not target.sources:
                continue
            record = next((r for r in self.records.find(target.setting) if r["key"] == target.key), None)
            if record is None or self.force:
                if self.force and record is not None:      # the new record replaces the old one with all its sources
                    target.sources += [s for s in record["sources"] if s not in target.sources]
                other = self._other_episodes(target)
                if other and not self.force:
                    self.refused.append(f"{target.setting} {target.key}: the records of this setting use {other}, so "
                                        f"the comparison would not be paired; use the same options or --force for all")
                    continue
                out.append(target)
                continue
            new = [s for s in target.sources if s not in record["sources"]]
            if new:
                record["sources"] += new
                write_json(self._record_path(record), record)
            print(f"{target.setting} {target.key} ({target.kind}): evaluated on {record['time']}, not repeated"
                  + (f"; {len(new)} new source(s) noted" if new else ""), flush=True)
        return out

    def _other_episodes(self, target: Target) -> str:
        """Backend and episodes of the records of a setting when they differ from those planned for ``target``."""
        backend, episodes = next(iter(plan(target, self.episodes, self.control, self.roads).items()))
        planned = backend, self.stream, self.first, episodes
        found = {(r["backend"], r["stream"], r["first"], r["episodes"]) for r in self.records.find(target.setting)}
        return "; ".join(f"{b}, {s} stream, episodes {f} to {f + n - 1}" for b, s, f, n in sorted(found - {planned}))

    def _record_path(self, record: dict) -> Path:
        return self.folder / "records" / record["setting"] / f"{record['key']}.json"

    def _block_path(self, target: Target, backend: str, first: int, count: int) -> Path:
        return self.folder / "blocks" / target.key / f"{backend}_{self.stream}_{self.first + first}_{count}.npz"

    def _missing(self, target: Target, stages: dict) -> list[tuple]:
        return [(target, backend, first, count) for backend, episodes in stages.items()
                for first, count in blocks(target.setting, backend, episodes)
                if not self._block_path(target, backend, first, count).exists()]

    # ---------------------------------------------------------------- log
    def log(self, event: str, target: Target, **details) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        name = "test_stream_log.jsonl" if self.stream == "test" else "rehearsal_log.jsonl"
        entry = {"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "event": event, "setting": target.setting,
                 "key": target.key, "kind": target.kind,
                 "runs": [s.get("folder") or s.get("label") for s in target.sources], "stream": self.stream,
                 **details}
        with open(self.folder / name, "a") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    # ---------------------------------------------------------------- run
    def forecast(self, jobs: list[tuple]) -> tuple[float, int]:
        """CPU seconds of the open blocks as far as the speed is known, and the number of blocks without one."""
        total, unknown = 0.0, 0
        for target, backend, _, count in jobs:
            speed = self.speed.get((target.setting, backend))
            total, unknown = total + count * (speed or 0.0), unknown + (speed is None)
        return total, unknown

    def _stop_requested(self) -> bool:
        self.stopping = self.stopping or (self.folder / "STOP").exists()
        return self.stopping

    def run(self, targets: list[Target]) -> int:
        """Simulates what is missing. Returns the number of rules for which the backends disagree."""
        targets = self.admit(targets)
        stages = {t.key: plan(t, self.episodes, self.control, self.roads) for t in targets}
        queue, version = [], commit()
        for target in targets:
            if self.force:
                for path in (self.folder / "blocks" / target.key).glob("*.npz"):
                    path.unlink()
            missing = self._missing(target, stages[target.key])
            total = sum(len(blocks(target.setting, b, n)) for b, n in stages[target.key].items())
            self.log("start", target, episodes={b: n for b, n in stages[target.key].items()}, first=self.first,
                     blocks=len(missing), blocks_kept=total - len(missing), forced=self.force, code=version)
            queue += missing or [(target, None, 0, 0)]
        disagree, running, waiting = 0, {}, {t.key: 0 for t in targets}
        for target, *_ in queue:
            waiting[target.key] += 1
        environ = dict(os.environ)
        os.environ.update({**THREADS, **JAX})                # read by the worker processes at their start
        try:
            with ProcessPoolExecutor(self.processes, get_context("spawn"), prepare_worker) as pool:
                while queue or running:
                    while queue and len(running) < self.processes and not self._stop_requested():
                        target, backend, first, count = queue.pop(0)
                        if backend is None:                  # all blocks exist, only the record is missing
                            waiting[target.key] = 0
                            disagree += self._finish(target, stages[target.key], version)
                            continue
                        job = pool.submit(simulate, target.setting, target.kind, target.program, backend,
                                          self.stream, self.first + first, count)
                        running[job] = target, backend, first, count
                    if not running:
                        if self.stopping:
                            break
                        continue
                    done, _ = wait(running, timeout=1.0, return_when=FIRST_COMPLETED)
                    for job in done:
                        target, backend, first, count = running.pop(job)
                        try:
                            block = job.result()
                        except BrokenProcessPool:
                            raise
                        except Exception as error:           # fault of this rule; the others continue
                            self._fail(target, error)
                            queue = [entry for entry in queue if entry[0].key != target.key]
                            continue
                        write_arrays(self._block_path(target, backend, first, count), cost=block["cost"], cpu=block["cpu"],
                                     wall=block["wall"], **block["actions"],
                                     **{f"part_{k}": v for k, v in block["parts"].items()})
                        self.speed[target.setting, backend] = block["cpu"] / count
                        waiting[target.key] -= 1
                        if waiting[target.key] == 0 and target.key not in self.failed:
                            disagree += self._finish(target, stages[target.key], version)
                            seconds, unknown = self.forecast(queue + list(running.values()))
                            if queue or running:
                                print(f"    open: {sum(v > 0 for v in waiting.values())} rules, about "
                                      f"{seconds / 3600:.2f} CPU hours"
                                      + (f" and {unknown} blocks of settings that were not timed yet" if unknown else ""),
                                      flush=True)
        finally:
            os.environ.clear()
            os.environ.update(environ)
        return disagree

    def _fail(self, target: Target, error: Exception) -> None:
        if target.key not in self.failed:
            self.failed[target.key] = f"{target.setting} {target.key}: {type(error).__name__}: {error}"
            self.log("failed", target, error=str(error)[:500])
            print(f"failed: {self.failed[target.key]}", flush=True)

    def _finish(self, target: Target, stages: dict, version: str) -> bool:
        """Joins the blocks, writes the record and removes the blocks. True when the backends disagree."""
        data = {}
        for backend, episodes in stages.items():
            paths = [self._block_path(target, backend, *block) for block in blocks(target.setting, backend, episodes)]
            loaded = [dict(np.load(p)) for p in paths]
            sizes = np.array([b["cost"].size for b in loaded])
            data[backend] = {
                "cost": np.concatenate([b["cost"] for b in loaded]), "cpu": float(sum(b["cpu"] for b in loaded)),
                "parts": {k[5:]: float(np.average([b[k] for b in loaded], weights=sizes))
                          for k in loaded[0] if k.startswith("part_")},
                "actions": {k: np.concatenate([b[k] for b in loaded]) for k in ("inspections", "repairs")
                            if k in loaded[0]}}
        record, arrays = summarize(target, stages, data, self.stream, self.first)
        record.update(time=time.strftime("%Y-%m-%dT%H:%M:%S%z"), code=version)
        write_arrays(self._path(target, ".npz"), **arrays)
        write_json(self._path(target, ".json"), record)
        self.log("end", target, mean=record["mean"], se=record["se"], agrees=record["agrees"])
        folder = self.folder / "blocks" / target.key
        for path in folder.glob("*.npz"):
            path.unlink()
        folder.rmdir()
        control = record["control"] or {}
        note = (f"{control['episodes_that_differ']} episodes differ from the simulator"
                if "episodes_that_differ" in control else
                f"{control['backend']} {control['mean']:.6g} ({control['se']:.2g}), z = {control['z']:.2f}"
                if control else "no second backend")
        print(f"{target.setting} {target.key} ({target.kind}): {record['mean']:.6g} (standard error {record['se']:.2g}, "
              f"{record['episodes']} episodes, {record['backend']}, {sum(record['cpu_seconds'].values()):.0f} CPU s); "
              f"{note}", flush=True)
        return record["agrees"] is False


# ------------------------------------------------------------------------------------------ command line
def collect(args) -> tuple[list[Target], list[str]]:
    """Targets named on the command line, the baselines of their settings and the runs that cannot be used."""
    targets, problems = [], []
    for folder in args.runs:
        if not (folder / "summary.json").exists():
            problems.append(f"{folder}: no summary, the run was not finished")
            continue
        try:
            found = select_from_run(folder)
        except ValueError as error:
            problems.append(str(error))
            continue
        targets.append(Target(found["setting"], RULE, found["program"], [found["source"]]))
        if args.other_accounting and get_setting(found["setting"]).family == "owf":
            name = found["setting"]
            other = name.removesuffix("_per_level") if name.endswith("_per_level") else name + "_per_level"
            targets.append(Target(other, RULE, found["program"], [found["source"]]))
    for path in args.rules:
        for line in path.read_text().splitlines():
            entry = json.loads(line)
            source = {k: v for k, v in entry.items() if k not in ("setting", "program")}
            if not source.get("label"):
                raise SystemExit(f"{path}: every rule needs a label")
            targets.append(Target(entry["setting"], RULE, entry["program"], [source]))
    names = dict.fromkeys([*args.settings, *(t.setting for t in targets)])
    return [Target.baseline(name, kind) for name in names for kind in args.baselines] + targets, problems


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--runs", type=Path, nargs="*", default=[], help="folders of finished search runs")
    p.add_argument("--rules", type=Path, nargs="*", default=[], help="JSON Lines files with further rules")
    p.add_argument("--settings", nargs="*", default=[], help="settings of which the baselines are evaluated")
    p.add_argument("--baselines", nargs="*", default=[EXPERT], choices=[k for k in KINDS if k != RULE])
    p.add_argument("--other-accounting", action="store_true",
                   help="evaluate wind farm rules on the other variant of the cost accounting, too")
    p.add_argument("--processes", type=int, default=4)
    p.add_argument("--roads", choices=("auto", "official", "simulator"), default="auto")
    p.add_argument("--control-episodes", type=int, default=CONTROL_EPISODES)
    p.add_argument("--out", type=Path, default=ROOT / "results/final")
    p.add_argument("--episodes", type=int, default=EPISODES)
    p.add_argument("--force", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="print the plan and the expected CPU time")
    p.add_argument("--rehearsal", action="store_true", help="use the score stream; needs another --out")
    args = p.parse_args(argv)
    stream, first = REHEARSAL if args.rehearsal else ("test", 0)
    if args.rehearsal == (args.out.resolve() == (ROOT / "results/final").resolve()):
        p.error("a rehearsal needs its own output folder, and the test stream writes to results/final only")
    if args.episodes != EPISODES and not args.rehearsal:
        p.error(f"the final evaluation uses {EPISODES} episodes")

    targets, problems = collect(args)
    for text in problems:
        print(f"skipped: {text}", flush=True)
    if not targets:
        print("nothing to evaluate")
        return 0
    if args.dry_run:
        known, total = expected_seconds(), 0.0
        for t in targets:
            stages = plan(t, args.episodes, args.control_episodes, args.roads)
            seconds = known.get((t.setting, "official"), 0.0) * stages.get("official", 0)
            total += seconds
            print(f"{t.setting:40s} {t.kind:17s} {t.key}  {stages}  {seconds:7.0f} CPU s")
        print(f"{len(targets)} rules, about {total / 3600:.1f} CPU hours without the simulator")
        return 0

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "STOP").unlink(missing_ok=True)
    with open(args.out / "lock", "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"another process writes to {args.out}") from None
        work = FinalEvaluation(args.out, stream, first, args.episodes, args.control_episodes, args.roads,
                               args.processes, args.force)

        def on_signal(number, frame):
            print("stop requested; the blocks in work are finished first", flush=True)
            work.stopping = True

        signal.signal(signal.SIGINT, on_signal)
        signal.signal(signal.SIGTERM, on_signal)
        disagree = work.run(targets)
    for text in work.refused:
        print(f"refused: {text}", flush=True)
    if work.stopping:
        return 3
    return 6 if work.failed else 4 if disagree else 5 if work.refused else 0


if __name__ == "__main__":
    sys.exit(main())
