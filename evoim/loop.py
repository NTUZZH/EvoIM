"""The search loop: asynchronous program evolution with a fixed number of language model calls.

Steady state
    The scheduler keeps up to ``requests_in_flight`` requests at the engine and up to ``workers`` evaluations
    in separate processes. There are no generations: each new prompt is built from the archive as it is at
    that moment, and each result enters the archive when it is finished. At most ``max_pending`` candidates
    are between prompt and archive, so prompts are not built from an outdated archive when evaluations are
    slower than the engine. With one request in flight the default is one candidate, and the search is
    strictly sequential.

One call
    1. An island is chosen (fewest calls so far), then a parent, possibly a second rule, and a task. The tasks
       are drawn with the probabilities 0.35 ``new``, 0.50 ``edit`` and 0.15 ``simplify``.
    2. The engine answers with a complete program. The program is extracted and checked on the syntax tree. When
       it breaks the interface only because numbers are written inside the function, these numbers are moved to
       PARAMS, where they are counted and tuned (``evoim.llm.declare_numbers``).
    3. A structure that was evaluated before in the run takes over the stored result and is not tuned again.
    4. Otherwise a worker runs the cascade: check of the untuned rule, tuning of the constants (first start at
       the constants of the engine, second start at those of the parent), score, feedback report.
    5. The result enters the archive and the log. A rule that the first stage rejects because its cost is far
       above the cost of the expert heuristic is logged and does not enter the archive; its structure may be
       proposed again with other constants. The initial programs always pass through all stages.
    An invalid program gets one repair request with the error message. It is a call of its own, it goes to the
    same island, and it is not repaired again.

Budget
    ``calls`` counts answers of the engine, repair answers included. Requests that fail for technical reasons
    do not count. The programs of the initial population are not calls.

Randomness
    All random choices of call i come from a generator seeded with (search seed, setting, i), and the seed sent
    to the engine and the seed of the tuner are derived in the same way. With one request in flight and an
    engine that is a fixed function of its input, a run is reproducible.

Files of a run
    ``run.json``        header: configuration, engine, versions, hashes of the code and of the prompts
    ``calls.jsonl``     one line per program with the full prompt, the full answer and all results
    ``answers.jsonl``   answers that were received; a line without a record in ``calls.jsonl`` is evaluated on resume
    ``archive.json``    state of the archive after the last record
    ``events.jsonl``    starts, stops and errors
    ``summary.json``    totals, best rule, reported rule, median cost of the rules written by the engine and
                        cost-complexity front; costs are those of the score stream, never of the test stream.
                        ``run_seconds`` adds up the sessions that ended regularly
                        The entry ``logic`` of the reported rule holds the logic check of ``evoim.checks`` (dead
                        conditions, constants without effect, dependence on the order of the components)
    ``rules/``          the rules of the front as program files; the flags of the reported rule stand above it
    A finished run is packed: ``calls.jsonl`` becomes ``calls.jsonl.gz`` and ``answers.jsonl``, whose content is
    part of it, is removed. ``read_calls`` reads both forms.

Stop and resume
    A stop lets the candidates in flight finish. After a crash the log is replayed: the archive, the counters
    and the waiting repairs are functions of the log, answers that were received are evaluated without a new
    request, and only requests without an answer are sent again.
"""
from __future__ import annotations

import difflib
import fcntl
import gzip
import hashlib
import json
import logging
import math
import os
import platform
import re
import shutil
import subprocess
import threading
import time
import zlib
from collections import deque
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import asdict, dataclass, field, fields, replace
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from queue import SimpleQueue

import numpy as np

from evoim import prompts
from evoim.archive import (Archive, ArchiveConfig, Program, cost_complexity_front, reported_rule,
                           structure_key)
from evoim.llm import (Answer, CostCapReached, EngineConfig, EngineError, Extracted, RequestCancelled,
                       declare_numbers, extract_program, make_client)
from evoim.program import NUMPY_FUNCTIONS, ProgramError, load_program
from evoim.sandbox import Worker, WorkerFailure

log = logging.getLogger("evoim.loop")

FEEDBACK_GROUPS = ("breakdown", "actions", "constraints", "heuristic", "learned", "tail")


# -------------------------------------------------------------------- configuration
@dataclass
class SearchConfig:
    setting: str
    seed: int = 1
    calls: int = 400
    profile: str = "small"                # name of the budget, part of the run name
    variant: str = "full"
    tuner: bool = True
    feedback_groups: tuple = FEEDBACK_GROUPS
    independent: bool = False             # rules without parents, archive and initial population
    repair: bool = True
    declare_numbers: bool = True          # move numbers from the function to PARAMS instead of rejecting the rule
    tasks: dict = field(default_factory=lambda: {"new": 0.35, "edit": 0.50, "simplify": 0.15})
    archive: ArchiveConfig = field(default_factory=ArchiveConfig)
    initial_files: tuple = ()             # further programs for the initial population
    card_file: str = ""                   # replaces the built-in problem card
    max_prompt_chars: int = 18000
    evaluation: dict = field(default_factory=dict)      # passed to the evaluator
    backend: str = "evoim.backend"        # module with the functions ``describe`` and ``evaluate``
    # The following entries change the speed of a run and may change when it is resumed.
    requests_in_flight: int = 8
    workers: int = 3
    max_pending: int = 0                  # 0: requests plus workers, or 1 with one request in flight
    evaluation_timeout_s: float = 3600.0
    pack: bool = True

    def __post_init__(self):
        if isinstance(self.archive, dict):
            self.archive = ArchiveConfig(**self.archive)
        self.feedback_groups = tuple(self.feedback_groups)
        self.initial_files = tuple(self.initial_files)
        unknown = set(self.feedback_groups) - set(FEEDBACK_GROUPS)
        if unknown:
            raise ValueError(f"unknown feedback groups {sorted(unknown)}")
        if set(self.tasks) - {"new", "edit", "simplify"} or not math.isclose(sum(self.tasks.values()), 1.0):
            raise ValueError("tasks needs probabilities of new, edit and simplify that add up to 1")
        if min(self.calls, self.requests_in_flight, self.workers) < 1:
            raise ValueError("calls, requests_in_flight and workers must be at least 1")

    @property
    def pending_limit(self) -> int:
        if self.max_pending:
            return self.max_pending
        return 1 if self.requests_in_flight == 1 else self.requests_in_flight + self.workers


MAY_CHANGE = {"calls", "requests_in_flight", "workers", "max_pending", "evaluation_timeout_s", "pack"}
ENGINE_MAY_CHANGE = {"base_url", "timeout_s", "attempts", "cap_usd", "ledger", "api_key_env", "delay_s"}


# Changes of the configuration per ablation variant. ``without`` removes feedback groups from the configured ones.
VARIANTS = {
    "full": {},
    "no_tuner": {"tuner": False},
    "score_only": {"feedback_groups": ()},
    "no_breakdown": {"without": ("breakdown",)},
    "no_actions": {"without": ("actions",)},
    "no_learned_reference": {"without": ("learned",)},
    "no_reference": {"without": ("learned", "heuristic")},
    "no_tail": {"without": ("tail",)},
    "single_island": {"archive": {"islands": 1}},
    "no_second_parent": {"archive": {"second_parent": 0.0}},
    "independent": {"independent": True},
}


def run_name(config: SearchConfig, engine: EngineConfig) -> str:
    return f"{config.setting}__{config.profile}__{config.variant}__{engine.name}__s{config.seed}"


def make_config(setting: str, seed: int, variant: str = "full", options: dict | None = None) -> SearchConfig:
    """Configuration from the options of a file, the ablation variant, the setting and the seed.

    A variant that removes feedback groups keeps all other configured groups. A variant that would remove nothing is
    an error, because its runs would repeat the full method under another name.
    """
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; use one of {sorted(VARIANTS)}")
    merged = dict(options or {})
    known = {f.name for f in fields(SearchConfig)}
    if set(merged) - known:
        raise ValueError(f"unknown options {sorted(set(merged) - known)}")
    changes = dict(VARIANTS[variant])
    removed = changes.pop("without", ())
    if removed:
        groups = tuple(merged.get("feedback_groups", FEEDBACK_GROUPS))
        merged["feedback_groups"] = tuple(g for g in groups if g not in removed)
        if merged["feedback_groups"] == groups:
            raise ValueError(f"the variant {variant!r} removes {removed}, but the configured feedback groups are {groups}")
    for key, value in changes.items():
        merged[key] = {**merged.get(key, {}), **value} if isinstance(value, dict) else value
    return SearchConfig(**{**merged, "setting": setting, "seed": seed, "variant": variant})


# -------------------------------------------------------------------- evaluation processes
class EvaluationPool:
    """Runs ``backend.evaluate(spec, task)`` in worker processes; one thread waits for each process."""

    def __init__(self, backend: str, spec: dict, workers: int, timeout: float):
        self.backend, self.spec, self.timeout = backend, spec, timeout
        self._workers = [Worker() for _ in range(workers)]
        self._idle: SimpleQueue = SimpleQueue()
        for worker in self._workers:
            self._idle.put(worker)
        self._threads = ThreadPoolExecutor(workers, thread_name_prefix="evaluate")

    def submit(self, task: dict) -> Future:
        return self._threads.submit(self._run, "evaluate", task)

    def describe(self) -> dict:
        about = self._threads.submit(self._run, "describe", None).result()
        return {k: v for k, v in about.items() if k not in ("wall_seconds", "cpu_seconds")}

    def check(self, task: dict) -> dict | None:
        """Result of the function ``check`` of the backend, or None when it has none."""
        return self._threads.submit(self._run, "check", task).result().get("check")

    def _run(self, function: str, task: dict | None):
        worker = self._idle.get()
        try:
            args = (f"{self.backend}:{function}", self.spec) + ((task,) if task is not None else ())
            for attempt in (1, 2):
                try:
                    return worker.run("evoim.loop:run_in_worker", args, timeout=self.timeout)
                except WorkerFailure:
                    if attempt == 2:
                        raise
                    worker.close()
        finally:
            self._idle.put(worker)

    def close(self) -> None:
        for worker in self._workers:
            worker.close()
        self._threads.shutdown(wait=True, cancel_futures=True)


def run_in_worker(call: tuple):
    """Entry point inside a worker process. Interrupts from the terminal are left to the scheduler."""
    import importlib
    import signal
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    name, *args = call
    module, function = name.split(":")
    start_wall, start_cpu = time.perf_counter(), time.process_time()
    found = getattr(importlib.import_module(module), function, None)
    if function == "check":                                  # optional; its result has its own entries
        result = {"check": found(*args) if found else None}
    elif found is None:
        raise AttributeError(f"the backend {module} has no function {function}")
    else:
        result = found(*args)
    return {**result, "wall_seconds": time.perf_counter() - start_wall,
            "cpu_seconds": time.process_time() - start_cpu}


# -------------------------------------------------------------------- files
def _plain(value):
    """Converts numpy values to JSON types; a value that is not finite becomes null."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


class _Lines:
    """Append-only file with one JSON object per line. An incomplete last line is removed when it is opened."""

    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.Lock()
        if path.exists():
            data = path.read_bytes()
            if data and not data.endswith(b"\n"):
                with open(path, "r+b") as handle:
                    handle.truncate(data.rfind(b"\n") + 1)
        self._handle = open(path, "ab")

    def append(self, entry: dict) -> None:
        line = (json.dumps(_plain(entry), ensure_ascii=False, allow_nan=False) + "\n").encode()
        with self._lock:
            self._handle.write(line)
            self._handle.flush()
            os.fsync(self._handle.fileno())

    def read(self) -> list[dict]:
        with open(self.path, "rb") as handle:
            return [json.loads(line) for line in handle]

    def close(self) -> None:
        self._handle.close()


def _write_json(path: Path, content: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(_plain(content), indent=1, ensure_ascii=False, allow_nan=False) + "\n")
    os.replace(temporary, path)


def read_calls(run_dir) -> list[dict]:
    """All records of a run, packed or not, in the order in which they were processed."""
    run_dir = Path(run_dir)
    packed = run_dir / "calls.jsonl.gz"
    path = run_dir / "calls.jsonl"
    with (open(path, "rb") if path.exists() else gzip.open(packed, "rb")) as handle:
        return [json.loads(line) for line in handle]


def _source_hash() -> str:
    root = Path(__file__).parent
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        digest.update(str(path.relative_to(root)).encode() + path.read_bytes())
    return digest.hexdigest()[:16]


def _git_state() -> dict:
    def git(*args):
        done = subprocess.run(["git", "-C", str(Path(__file__).parent), *args], capture_output=True, text=True)
        return done.stdout.strip() if done.returncode == 0 else ""
    return {"commit": git("rev-parse", "HEAD"), "changed_files": bool(git("status", "--porcelain", "--", "."))}


def _versions() -> dict:
    out = {"python": platform.python_version()}
    for package in ("numpy", "numba", "scipy", "cma", "openai", "anthropic"):
        try:
            out[package] = version(package)
        except PackageNotFoundError:
            pass
    return out


def changed_lines(parent: str, child: str) -> int:
    """Number of lines that differ between two rules; comments and values of constants do not count."""
    def lines(text):
        out = []
        for line in text.splitlines():
            line = re.sub(r"\s*#.*$", "", line).rstrip()
            constant = re.match(r'\s*"(\w+)"\s*:\s*\(', line)
            if line.strip():
                out.append(constant[1] if constant else line)
        return out
    blocks = difflib.SequenceMatcher(None, lines(parent), lines(child), autojunk=False).get_opcodes()
    return sum(max(i2 - i1, j2 - j1) for tag, i1, i2, j1, j2 in blocks if tag != "equal")


# -------------------------------------------------------------------- the search
@dataclass
class Call:
    index: int
    kind: str                             # "new" or "repair"
    island: int
    task: str
    parents: list
    messages: list
    seed: int
    repair_of: str = ""
    answer: Answer | None = None
    found: Extracted | None = None        # program text and reason taken from the answer
    program: object = None                # the checked program
    declared: int = 0                     # numbers moved from the function to PARAMS

    @property
    def id(self) -> str:
        return f"c{self.index:04d}"

    def request(self) -> dict:
        """The part that is stored together with the answer."""
        return {k: getattr(self, k) for k in ("index", "kind", "island", "task", "parents", "messages", "seed",
                                              "repair_of")}


class SearchRun:
    """One run: one setting, one search seed, one engine, one variant."""

    def __init__(self, config: SearchConfig, engine: EngineConfig, run_dir, client=None, force: bool = False):
        self.config, self.engine = config, engine
        self.dir = Path(run_dir)
        self.force = force
        self.run_id = run_name(config, engine)
        self.client = client or make_client(engine, self.run_id)
        self.archive = Archive(config.archive)
        self.programs: dict[str, Program] = {}               # all valid programs of the run
        self.known: dict[str, dict] = {}                     # structure -> record of its evaluation
        self.done: set[int] = set()                          # indices of processed calls
        self.open: set[int] = set()                          # indices of calls in flight
        self.repairs: deque = deque()                        # records that wait for a repair request
        self.island_calls = [0] * config.archive.islands
        self.totals = {"valid": 0, "invalid": 0, "duplicates": 0, "repairs": 0, "prompt_tokens": 0,
                       "response_tokens": 0, "usd": 0.0, "llm_seconds": 0.0, "evaluation_wall_seconds": 0.0,
                       "evaluation_cpu_seconds": 0.0, "tuner_evaluations": 0}
        self.order = 0
        self.restored = False                                # True when the state on disk has been read
        self.halt: tuple[str, str] | None = None             # status and message that end the run
        self.waiting_answers: list[Call] = []                # answers of an earlier session without a record
        self.initial_ids: list[str] = []
        self.logic: dict | None = None                       # logic check of the reported rule
        self.pending: dict[Future, Call] = {}
        self._stop = threading.Event()
        self._setting_key = zlib.crc32(config.setting.encode())

    # ---------------------------------------------------------------- control
    def request_stop(self) -> None:
        """Ends the run after the candidates in flight; the run can be resumed."""
        self._stop.set()

    @property
    def stopping(self) -> bool:
        return self._stop.is_set()

    def run(self, max_seconds: float | None = None) -> dict:
        self.dir.mkdir(parents=True, exist_ok=True)
        start = time.perf_counter()
        self.deadline = None if max_seconds is None else start + max_seconds
        with open(self.dir / "lock", "w") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError(f"another process works on {self.dir}") from None
            self._open_files()
            self.pool = EvaluationPool(self.config.backend, self._evaluation_spec(), self.config.workers,
                                       self.config.evaluation_timeout_s)
            self.requests = ThreadPoolExecutor(self.config.requests_in_flight, thread_name_prefix="request")
            try:
                self._prepare()
                self._search()
                self._check_reported()
            except (EngineError, WorkerFailure) as error:
                self.halt = self.halt or (_status_of(error), str(error))
            finally:
                self._stop.set()
                self.requests.shutdown(wait=True, cancel_futures=True)
                self.pool.close()
                self.client.close()
                summary = self._finish(time.perf_counter() - start) if self.restored else None
                for lines in (self.calls_file, self.answers_file, self.events_file):
                    lines.close()
        if summary is None:
            raise RuntimeError(self.halt[1])
        return summary

    # ---------------------------------------------------------------- start and resume
    def _evaluation_spec(self) -> dict:
        c = self.config
        return {"setting": c.setting, "seed": c.seed, "tuner": c.tuner, "feedback_groups": list(c.feedback_groups),
                "options": c.evaluation}

    def _open_files(self) -> None:
        packed, calls = self.dir / "calls.jsonl.gz", self.dir / "calls.jsonl"
        if packed.exists() and not calls.exists():
            with gzip.open(packed, "rb") as source, open(self.dir / "calls.tmp", "wb") as target:
                shutil.copyfileobj(source, target)
            os.replace(self.dir / "calls.tmp", calls)
            packed.unlink()
        self.calls_file = _Lines(calls)
        self.answers_file = _Lines(self.dir / "answers.jsonl")
        self.events_file = _Lines(self.dir / "events.jsonl")

    def _event(self, name: str, **details) -> None:
        self.events_file.append({"event": name, "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                                 "calls": len(self.done), **details})

    def _prepare(self) -> None:
        self.about = self.pool.describe()
        c, about = self.config, self.about
        if c.card_file:
            self.card = Path(c.card_file).read_text().strip()
        else:
            self.card = prompts.problem_card(c.setting, about.get("discount"), about.get("horizon"),
                                             about.get("rows_per_turbine", 2))
        self.interface = prompts.interface_text(about["n"], about["asset_fields"], about["system_fields"],
                                                about["actions"], NUMPY_FUNCTIONS, about.get("family", ""),
                                                about.get("has_budget", False))
        header = {
            "run_id": self.run_id, "setting": c.setting, "search_seed": c.seed, "variant": c.variant,
            "config": asdict(c), "engine": self.engine.record(), "engine_identity": {},
            "evaluator": {k: v for k, v in about.items() if k != "initial_programs"},
            "prompt_version": prompts.prompt_version(), "source_hash": _source_hash(), "git": _git_state(),
            "versions": _versions(), "cpu_affinity": sorted(os.sched_getaffinity(0)),
            "problem_card": self.card, "interface": self.interface,
            "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        path = self.dir / "run.json"
        if path.exists():
            changes = self._changes(json.loads(path.read_text()), json.loads(json.dumps(_plain(header))))
            if changes and not self.force:
                raise ValueError(f"the run was started with other values of {changes}; use a new run folder")
            self._replay()
            self.restored = True
            self._event("resume", engine_identity=self.client.identity(), changes=changes,
                        source_hash=header["source_hash"])
        else:
            self.restored = True
            header["engine_identity"] = self.client.identity()
            _write_json(path, header)
            self._event("start", engine_identity=header["engine_identity"])
        if not c.independent:
            self._initial_population()

    @staticmethod
    def _changes(old: dict, new: dict) -> list[str]:
        out = [k for k in ("setting", "search_seed", "variant", "prompt_version", "problem_card", "interface")
               if old[k] != new[k]]
        out += [f"evaluator.{k}" for k in {**old["evaluator"], **new["evaluator"]}
                if old["evaluator"].get(k) != new["evaluator"].get(k)]
        out += [f"config.{k}" for k in new["config"] if k not in MAY_CHANGE
                and old["config"].get(k) != new["config"][k]]
        out += [f"engine.{k}" for k in new["engine"] if k not in ENGINE_MAY_CHANGE
                and old["engine"].get(k) != new["engine"][k]]
        return out

    def _replay(self) -> None:
        records = self.calls_file.read()
        repaired = {r["repair_of"] for r in records if r["repair_of"]}
        for record in records:
            if record["iteration"]:
                self._count_call(record["iteration"], record["island"])
                if record["kind"] == "new" and record["parent_ids"] and not self.config.independent:
                    self.archive.count_draw(record["island"], self.programs[record["parent_ids"][0]].cell)
            self._apply(record)
        snapshot = self.dir / "archive.json"
        if snapshot.exists():
            saved = json.loads(snapshot.read_text())
            if saved["records"] == len(records) and saved["digest"] != self.archive.digest() and not self.force:
                raise RuntimeError("the log does not reproduce the saved archive; the archive rules have changed")
        for line in self.answers_file.read():
            if line["index"] in self.done or line["index"] in self.open:
                continue
            answer = Answer(**line.pop("answer"))
            call = Call(**line, answer=answer)
            self.waiting_answers.append(call)
            self.open.add(call.index)
            self.island_calls[call.island] += 1
            if call.kind == "repair":
                repaired.add(call.repair_of)
            elif call.parents:
                self.archive.count_draw(call.island, self.programs[call.parents[0]].cell)
        self.repairs = deque(r for r in self.repairs if r["program_id"] not in repaired)
        log.info("resumed with %d calls, %d answers to evaluate", len(self.done), len(self.waiting_answers))

    def _initial_population(self) -> None:
        texts = [(f"initial_{name}", text) for name, text in self.about["initial_programs"]]
        texts += [(f"initial_{Path(path).stem}", Path(path).read_text()) for path in self.config.initial_files]
        required = len(self.about["initial_programs"])
        present = set(self.initial_ids)
        jobs = []
        for position, (name, text) in enumerate(texts):
            if name in present:
                continue
            record = self._new_record(name, 0, -1, "initial", "", [])
            try:
                program = load_program(text)
                task = self._task(program.render(), None, position, initial=True)
                jobs.append((position, record, program, self.pool.submit(task)))
            except ProgramError as error:
                jobs.append((position, record, None, error))
        for position, record, program, job in jobs:
            try:
                if isinstance(job, ProgramError):
                    raise job
                self._add_result(record, program, job.result())
            except ProgramError as error:
                self._add_violation(record, error)
                if position < required:
                    raise RuntimeError(f"{record['program_id']} is not valid: {error}") from error
            if position < required and not (record["valid"] and record["stage3_cost"] is not None):
                raise RuntimeError(f"{record['program_id']} has no score: {record['violation'] or 'rejected'}")
            self._close_record(record)

    # ---------------------------------------------------------------- scheduler
    def _search(self) -> None:
        for call in self.waiting_answers:
            self._receive(call)
        self.waiting_answers = []
        while True:
            while not self._ending() and self._requests_running() < self.config.requests_in_flight \
                    and len(self.pending) < self.config.pending_limit:
                call = self._next_call()
                if call is None:
                    break
                self.pending[self.requests.submit(self._request, call)] = call
            if not self.pending:
                return
            finished, _ = wait(self.pending, timeout=0.5, return_when=FIRST_COMPLETED)
            for future in sorted(finished, key=lambda f: self.pending[f].index):
                self._advance(future)

    def _ending(self) -> bool:
        if not self._stop.is_set() and ((self.deadline and time.perf_counter() > self.deadline)
                                        or (self.dir / "STOP").exists()):
            self._stop.set()
        return self._stop.is_set() or self.halt is not None

    def _requests_running(self) -> int:
        return sum(call.answer is None for call in self.pending.values())

    def _advance(self, future: Future) -> None:
        call = self.pending.pop(future)
        try:
            result = future.result()
        except RequestCancelled:                             # the call is repeated when the run is resumed
            self.open.discard(call.index)
            return
        except (EngineError, CostCapReached, WorkerFailure) as error:
            self.open.discard(call.index)
            if self.halt is None:
                self.halt = (_status_of(error), str(error))
                log.error("%s: %s", *self.halt)
            self._stop.set()                                 # ends the waiting times of the other requests
            return
        except ProgramError as error:                        # fault of the program, found by the worker
            self._close_call(call, violation=error)
            return
        if call.answer is None:
            call.answer = result
            self._receive(call)
        else:
            self._close_call(call, result=result)

    def _count_call(self, index: int, island: int) -> None:
        self.done.add(index)
        self.island_calls[island] += 1

    def _next_call(self) -> Call | None:
        used = self.done | self.open
        if len(used) >= self.config.calls:
            return None
        index = 1
        while index in used:
            index += 1
        rng = np.random.default_rng([self.config.seed, self._setting_key, index])
        seed = int(rng.integers(2 ** 31 - 1))
        if self.repairs:
            origin = self.repairs.popleft()
            messages = prompts.repair_messages(origin["messages"], origin["response"], origin["violation"],
                                               self.config.max_prompt_chars)
            call = Call(index, "repair", origin["island"], origin["task"], origin["parent_ids"], messages, seed,
                        repair_of=origin["program_id"])
        else:
            island = int(np.argmin(self.island_calls))
            if self.config.independent:
                task, parents = "independent", []
            else:
                parents = self.archive.select(island, rng)
                task = str(rng.choice(list(self.config.tasks), p=list(self.config.tasks.values())))
            messages, shown = prompts.build_messages(
                self.card, self.interface, task, parents, tuner=self.config.tuner,
                feedback=bool(self.config.feedback_groups), breakdown="breakdown" in self.config.feedback_groups,
                max_chars=self.config.max_prompt_chars)
            call = Call(index, "new", island, task, [p.id for p in parents[:shown]], messages, seed)
        self.open.add(index)
        self.island_calls[call.island] += 1
        return call

    def _request(self, call: Call) -> Answer:
        """Runs in a request thread. The answer is on disk before anything else happens to it."""
        answer = self.client.complete(call.messages, call.seed, self._stop)
        # Half of a surrogate pair cannot be written to a file; it is replaced by a question mark.
        answer.text, answer.reasoning = (s.encode("utf-8", "replace").decode() for s in (answer.text, answer.reasoning))
        self.answers_file.append({**call.request(), "answer": asdict(answer)})
        return answer

    def _receive(self, call: Call) -> None:
        """Extracts and checks the program of an answer and sends it to a worker."""
        found = call.found = extract_program(call.answer.text, call.answer.finish_reason)
        if found.error:
            self._close_call(call, violation=ProgramError("answer", found.error))
            return
        try:
            call.program = load_program(found.program)
        except ProgramError as error:
            text, call.declared = declare_numbers(found.program) if self.config.declare_numbers else ("", 0)
            try:
                if not call.declared:
                    raise error
                call.program = load_program(text)
            except ProgramError:                             # the message on the original text is the useful one
                self._close_call(call, violation=error)
                return
        text = call.program.render()
        earlier = self.known.get(self._structure(text))
        if earlier is not None:
            self._close_call(call, earlier=earlier)
            return
        parent = self.programs[call.parents[0]].constants if call.parents else None
        self.pending[self.pool.submit(self._task(text, parent, call.index))] = call

    def _task(self, text: str, parent_constants: dict | None, position: int, initial: bool = False) -> dict:
        seed = np.random.SeedSequence([self.config.seed, self._setting_key, position, 7]).generate_state(1)[0]
        return {"program": text, "parent_constants": parent_constants, "seed": int(seed >> 1), "initial": initial}

    def _structure(self, text: str) -> str:
        return structure_key(text, keep_values=not self.config.tuner)

    # ---------------------------------------------------------------- records
    def _new_record(self, program_id, iteration, island, kind, task, parents) -> dict:
        return {
            "run_id": self.run_id, "setting": self.config.setting, "search_seed": self.config.seed,
            "iteration": iteration, "program_id": program_id, "kind": kind, "task": task, "island": island,
            "parent_ids": parents, "repair_of": "", "engine": self.engine.name if iteration else "",
            "prompt_tokens": 0, "response_tokens": 0, "finish_reason": "", "usd": 0.0, "llm_seconds": 0.0,
            "attempts": 0, "reason": "", "program_text": "", "valid": False, "violation": "", "violation_kind": "",
            "duplicate_of": "", "changed_lines": None, "declared_numbers": 0, "constants_before": {},
            "constants_after": {}, "tuner_evaluations": 0, "stage1_cost": None, "stage3_cost": None, "stage3_se": None, "score": None,
            "cost_parts": {}, "complexity": None, "logic_lines": None, "inspection_intensity": None,
            "feedback_text": "", "evaluation": {}, "wall_seconds": 0.0, "cpu_seconds": 0.0, "archive": "",
        }

    @staticmethod
    def _add_violation(record: dict, error: ProgramError) -> None:
        record.update(valid=False, violation=str(error), violation_kind=error.kind)

    def _add_result(self, record: dict, program, result: dict) -> None:
        record.update(program_text=program.render(), constants_before=program.constants,
                      complexity=program.complexity, logic_lines=program.logic_lines)
        record.update({k: _plain(v) for k, v in result.items() if k in record})
        record["evaluation"] = {k: _plain(v) for k, v in result.items() if k not in record}

    def _close_call(self, call: Call, result: dict | None = None, violation: ProgramError | None = None,
                    earlier: dict | None = None) -> None:
        answer, found, program = call.answer, call.found, call.program
        record = self._new_record(call.id, call.index, call.island, call.kind, call.task, call.parents)
        record.update(repair_of=call.repair_of, prompt_tokens=answer.prompt_tokens, attempts=answer.attempts,
                      response_tokens=answer.response_tokens, finish_reason=answer.finish_reason, usd=answer.usd,
                      llm_seconds=answer.seconds, reason=found.reason, program_text=found.program)
        if program is not None:
            record.update(program_text=program.render(), constants_before=program.constants,
                          complexity=program.complexity, logic_lines=program.logic_lines,
                          declared_numbers=call.declared)
            if call.parents:
                record["changed_lines"] = changed_lines(self.programs[call.parents[0]].text, record["program_text"])
        if result is not None:
            self._add_result(record, program, result)
        elif violation is not None:
            self._add_violation(record, violation)
        else:
            copied = ("valid", "violation", "violation_kind", "constants_after", "stage1_cost", "stage3_cost",
                      "stage3_se", "score", "cost_parts", "complexity", "logic_lines", "inspection_intensity",
                      "feedback_text")
            record.update({k: earlier[k] for k in copied}, duplicate_of=earlier["program_id"])
        record["messages"], record["response"] = call.messages, answer.text
        if answer.reasoning:
            record["reasoning"] = answer.reasoning
        self.open.discard(call.index)
        self.done.add(call.index)
        self._close_record(record)

    def _close_record(self, record: dict) -> None:
        """Applies a record to the archive, writes it and saves the state."""
        record["archive"] = self._apply(record)
        self.calls_file.append(record)
        _write_json(self.dir / "archive.json", {"records": self.order, "digest": self.archive.digest(),
                                                **self.archive.state()})
        if record["valid"]:
            best = min((p.cost for p in self.programs.values()), default=math.nan)
            cost = record["stage3_cost"] or record["stage1_cost"]
            outcome = f"cost {cost:.5g}, best {best:.5g}, {record['archive']}"
        else:
            outcome = f"not valid ({record['violation_kind']}): {record['violation'][:100]}"
        log.info("%s %s island %d: %s", record["program_id"], record["task"] or record["kind"], record["island"], outcome)

    def _apply(self, record: dict) -> str:
        """The effect of a record on the state. Used for new records and for the replay of a log."""
        self.order += 1
        t = self.totals
        for total, name in (("prompt_tokens",) * 2, ("response_tokens",) * 2, ("usd",) * 2, ("llm_seconds",) * 2,
                            ("evaluation_wall_seconds", "wall_seconds"), ("evaluation_cpu_seconds", "cpu_seconds"),
                            ("tuner_evaluations",) * 2):
            t[total] += record[name] or 0
        initial = record["iteration"] == 0
        t["repairs"] += record["kind"] == "repair"
        t["duplicates"] += bool(record["duplicate_of"])
        if not initial:
            t["valid" if record["valid"] else "invalid"] += 1
        scored = record["valid"] and record["stage3_cost"] is not None
        if record["program_text"] and not record["duplicate_of"] and record["violation_kind"] != "answer" \
                and (scored or not record["valid"]):
            self.known.setdefault(self._structure(record["program_text"]), record)
        outcome = "too costly" if record["valid"] and not scored else "not inserted"
        if scored and not record["duplicate_of"]:
            program = Program(
                id=record["program_id"], text=load_program(record["program_text"]).render(record["constants_after"]),
                constants=record["constants_after"], score=record["score"], cost=record["stage3_cost"],
                cost_se=record["stage3_se"] or 0.0, complexity=record["complexity"],
                intensity=record["inspection_intensity"] or 0.0, structure=self._structure(record["program_text"]),
                feedback=record["feedback_text"], cost_parts=record["cost_parts"], order=self.order)
            self.programs[program.id] = program
        if self.config.independent:
            outcome = "not used"
        elif scored:
            program = self.programs[record["duplicate_of"] or record["program_id"]]
            if initial:
                outcome = [self.archive.insert(program, i) for i in range(self.config.archive.islands)][0]
            else:
                outcome = self.archive.insert(program, record["island"])
        if initial:
            self.initial_ids.append(record["program_id"])
        elif not self.config.independent:
            self.archive.close_call()
        if not record["valid"] and record["kind"] == "new" and self.config.repair and not record["duplicate_of"]:
            self.repairs.append(record)
        return outcome

    # ---------------------------------------------------------------- end
    @property
    def _complete(self) -> bool:
        return len(self.done) >= self.config.calls and not self.open

    def _check_reported(self) -> None:
        """Logic check of the reported rule of a finished run. It informs the reader and does not change the choice."""
        rule = reported_rule(list(self.programs.values())) if self._complete else None
        if rule is None:
            return
        try:
            self.logic = self.pool.check({"program": rule.text})
        except (ProgramError, WorkerFailure) as error:       # the result of the search does not depend on the check
            self.logic = {"error": str(error).strip().splitlines()[-1]}
        for flag in (self.logic or {}).get("flags", []):
            log.warning("reported rule %s: %s", rule.id, flag["text"])

    def _finish(self, seconds: float) -> dict:
        complete = self._complete
        status = "finished" if complete else self.halt[0] if self.halt else "stopped"
        found = list(self.programs.values())
        written = [p.cost for p in found if p.id not in self.initial_ids]      # distinct rules of the engine
        front, rule = cost_complexity_front(found), reported_rule(found)
        self._event("end", status=status, message=self.halt[1] if self.halt else "", seconds=round(seconds, 2))
        active = sum(e.get("seconds", 0.0) for e in self.events_file.read())
        summary = {
            "run_id": self.run_id, "setting": self.config.setting, "search_seed": self.config.seed,
            "variant": self.config.variant, "engine": self.engine.name, "status": status,
            "message": self.halt[1] if self.halt else "", "calls": len(self.done), "budget": self.config.calls,
            **self.totals, "run_seconds": active, "archive_digest": self.archive.digest(),
            "median_cost": float(np.median(written)) if written else None,
            "best": _brief(min(found, key=lambda p: (p.cost, p.complexity), default=None)), "reported": _brief(rule),
            "front": [_brief(p) for p in front],
        }
        if rule is not None:
            summary["reported"]["logic"] = self.logic
        if found:
            rules = self.dir / "rules"
            rules.mkdir(exist_ok=True)
            for old in rules.glob("*.py"):
                old.unlink()
            for p in front:
                (rules / f"{p.id}.py").write_text(
                    f"# setting {self.config.setting}, search cost {p.cost:.6g} (standard error {p.cost_se:.2g}), "
                    f"complexity {p.complexity}\n"
                    + "".join(f"# logic check: {flag['text']}\n" for flag in (self.logic or {}).get("flags", [])
                              if p.id == rule.id) + p.text)
        _write_json(self.dir / "summary.json", summary)
        if complete and self.config.pack:
            with open(self.dir / "calls.jsonl", "rb") as source, \
                    gzip.open(self.dir / "calls.tmp", "wb", compresslevel=6) as target:
                shutil.copyfileobj(source, target)
            os.replace(self.dir / "calls.tmp", self.dir / "calls.jsonl.gz")
            (self.dir / "calls.jsonl").unlink()
            (self.dir / "answers.jsonl").unlink()
        return summary


def _status_of(error: Exception) -> str:
    return {CostCapReached: "cost_cap", EngineError: "engine_error"}.get(type(error), "evaluator_error")


def _brief(program: Program | None) -> dict | None:
    if program is None:
        return None
    return {"id": program.id, "cost": program.cost, "cost_se": program.cost_se, "score": program.score,
            "complexity": program.complexity, "inspection_intensity": program.intensity,
            "constants": program.constants, "text": program.text}
