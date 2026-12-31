"""Runs a list of rule searches against one model server.

    python scripts/campaign.py scripts/campaigns/main_light.yaml --dry-run
    python scripts/campaign.py scripts/campaigns/main_light.yaml
    python scripts/campaign.py scripts/campaigns/main_light.yaml --status
    touch results/campaign/main_light.stop

Every search is a process of its own that executes ``scripts/run_search.py``. The campaign starts as many searches
as the limits allow, starts the next one when a search ends, and writes every event to
``results/campaign/<name>.jsonl``. The same command continues a campaign: what is finished is read from the run
folders, not from the log of the campaign.

Campaign file (YAML)
    runs, search, engine   run folder, options of the search, engine file; defaults of all jobs
    limits                 ``requests`` in flight at the server and evaluation ``workers``, over all searches
    per_run                ``requests`` and ``workers`` of one search. They are fixed, because they decide how old the
                           archive is when a prompt is built, so all searches of a comparison need the same values
    memory_gb              ``available``: free memory of the machine that must remain after a start;
                           ``project``: limit for all processes of the campaign; ``per_run``: expected size of a
                           search, replaced by the largest measured size when that is larger
    jobs                   list of blocks with ``settings``, ``seeds``, ``variants``, ``engines``, ``profile``, ``calls``,
                           ``initial`` (file patterns; ``{setting}`` is replaced) and, if they differ from the
                           defaults, ``runs`` and ``search``. A block is executed seed by seed, so that every
                           setting has one search before a setting gets its second one.

Stop
    A file ``results/campaign/<name>.stop``, Ctrl-C or SIGTERM. The searches finish the candidates in flight. A
    search that still works after ``GRACE`` seconds is ended at once; it loses only evaluations that it repeats
    when it continues, no answer of the model. The campaign ends within one minute.

Failures
    Without an answer of the model server no search is started, and searches that end for this reason are queued
    again. After ``ENGINE_FAILURES`` such ends without progress the campaign ends. A search that fails for another
    reason is tried once more and then left out. A search that reaches the cost limit of its engine ends all
    searches with this engine. A search that was stopped from outside (file STOP in its folder) is left alone.

Exit codes: 0 all searches finished, 3 stopped, 4 model server not available, 6 at least one search failed.
"""
from __future__ import annotations

import argparse
import fcntl
import glob
import heapq
import importlib.util
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evoim.loop import run_name  # noqa: E402

FOLDER = ROOT / "results/campaign"
GRACE = 35.0                    # seconds between the request to stop and the end of a search by force
POLL = 1.0
REPORT = 60.0                   # seconds between two progress lines
MEMORY = 5.0                    # seconds between two measurements of the memory
RETRY = 30.0                    # seconds between two attempts when no search can start
ENGINE_FAILURES = 5
ATTEMPTS = 2
GB = 2 ** 30


def load_script(name: str):
    """A script of this folder as a module."""
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
        sys.modules[name] = module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return sys.modules[name]


# ------------------------------------------------------------------------------------------ jobs
@dataclass
class Job:
    """One search: its command line, its folder and what is known about its speed."""

    arguments: list[str]
    name: str
    folder: Path
    setting: str
    group: tuple                          # searches of one group need a similar time per call
    engine: object                        # evoim.llm.EngineConfig
    budget: int
    attempts: int = 0
    process: subprocess.Popen | None = None
    started: float = 0.0
    calls_before: int = 0
    peak: float = 0.0                     # largest memory of this session, bytes
    _lines: tuple = (0, 0)                # bytes read and lines counted of calls.jsonl

    def summary(self) -> dict:
        path = self.folder / "summary.json"
        return json.loads(path.read_text()) if path.exists() else {}

    def finished(self) -> bool:
        s = self.summary()
        return s.get("status") == "finished" and s["calls"] >= self.budget

    def busy(self) -> bool:
        """True when a process outside this campaign works on the search, for example after a crash of the campaign."""
        path = self.folder / "lock"
        if not path.exists():
            return False
        with path.open("r") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
        return False

    def calls(self) -> int:
        """Number of processed calls, from the lines of the log that belong to a call."""
        path = self.folder / "calls.jsonl"
        if not path.exists():
            return self.summary().get("calls", 0)
        read, count = self._lines
        size = path.stat().st_size
        if size < read:
            read = count = 0
        if size > read:
            with path.open("rb") as handle:
                handle.seek(read)
                block = handle.read(size - read)
            block = block[:block.rfind(b"\n") + 1]
            count += sum(b'"iteration": 0,' not in line[:400] for line in block.splitlines())
            read += len(block)
        self._lines = read, count
        return count


def read_campaign(path: Path) -> tuple[dict, list[Job]]:
    """Options and jobs of a campaign file. Faulty entries are reported before anything starts."""
    run_search = load_script("run_search")
    content = yaml.safe_load(path.read_text())
    known = {"runs", "search", "engine", "limits", "per_run", "memory_gb", "jobs"}
    if set(content) - known or not content.get("jobs"):
        raise ValueError(f"{path}: allowed entries are {sorted(known)}, and jobs must not be empty")
    options = {"limits": {"requests": 16, "workers": 4, **content.get("limits", {})},
               "per_run": {"requests": 4, "workers": 1, **content.get("per_run", {})},
               "memory_gb": {"available": 6.0, "project": 10.0, "per_run": 1.0, **content.get("memory_gb", {})}}
    for key in ("requests", "workers"):
        if options["per_run"][key] > options["limits"][key]:
            raise ValueError(f"{path}: one search needs more {key} than the limit of the campaign")
    jobs: dict[Path, Job] = {}
    for block in content["jobs"]:
        unknown = set(block) - {"settings", "seeds", "variants", "engines", "profile", "calls", "initial", "runs", "search"}
        if unknown:
            raise ValueError(f"{path}: unknown entries {sorted(unknown)} of a job")
        for seed in block.get("seeds", [1]):
            for setting in block["settings"]:
                for variant in block.get("variants", ["full"]):
                    for engine in block.get("engines", [content.get("engine", "configs/engines/scripted.yaml")]):
                        job = _job(run_search, content, options, block, setting, seed, variant, engine)
                        if job.folder in jobs:
                            raise ValueError(f"{path}: {job.name} occurs twice in {job.folder.parent}")
                        jobs[job.folder] = job
    return options, list(jobs.values())


def _job(run_search, content, options, block, setting, seed, variant, engine) -> Job:
    runs = ROOT / block.get("runs", content.get("runs", "runs"))
    arguments = ["--setting", setting, "--seed", str(seed), "--variant", variant, "--engine", str(ROOT / engine),
                 "--search", str(ROOT / block.get("search", content.get("search", "configs/search.yaml"))),
                 "--runs", str(runs), "--requests", str(options["per_run"]["requests"]),
                 "--workers", str(options["per_run"]["workers"])]
    for key in ("profile", "calls"):
        if key in block:
            arguments += [f"--{key}", str(block[key])]
    initial = []
    for pattern in block.get("initial", []):
        found = sorted(glob.glob(str(ROOT / pattern.format(setting=setting))))
        if not found:
            raise ValueError(f"{setting}: no file matches {pattern.format(setting=setting)}")
        initial += found
    if initial:
        arguments += ["--initial", *initial]
    config, engine_config = run_search.configuration(run_search.arguments(arguments))
    name = run_name(config, engine_config)
    return Job(arguments, name, runs / name, setting, (setting, config.profile, variant, engine_config.name),
               engine_config, config.calls)


# ------------------------------------------------------------------------------------------ machine
def available_memory() -> float:
    with open("/proc/meminfo") as handle:
        return next(int(line.split()[1]) * 1024 for line in handle if line.startswith("MemAvailable"))


def group_memory(groups: set[int]) -> dict[int, float]:
    """Resident memory of the process groups that the campaign has started."""
    total, page = dict.fromkeys(groups, 0.0), os.sysconf("SC_PAGE_SIZE")
    for stat in glob.glob("/proc/[0-9]*/stat"):
        try:
            with open(stat) as handle:
                fields = handle.read().rsplit(")", 1)[1].split()
        except OSError:                                   # the process has ended
            continue
        if int(fields[2]) in total:
            total[int(fields[2])] += int(fields[21]) * page
    return total


def server_ready(engine) -> bool:
    if engine.kind != "openai" or getattr(engine, "priced", False):
        return True                                       # no server, or a paid one that is not asked for free
    try:
        with urllib.request.urlopen(engine.base_url.rstrip("/") + "/models", timeout=5) as answer:
            return answer.status == 200
    except OSError:
        return False


# ------------------------------------------------------------------------------------------ the campaign
@dataclass
class Campaign:
    name: str
    options: dict
    jobs: list[Job]
    folder: Path = FOLDER
    waiting: deque = field(default_factory=deque)
    running: list = field(default_factory=list)
    speed: dict = field(default_factory=dict)             # group -> [seconds, calls] of earlier sessions
    failed: list = field(default_factory=list)
    stop: bool = False
    largest: float = 0.0
    engine_failures: int = 0

    @property
    def stop_file(self) -> Path:
        return self.folder / f"{self.name}.stop"

    @property
    def log_file(self) -> Path:
        return self.folder / f"{self.name}.jsonl"

    # ---------------------------------------------------------------- log
    def log(self, event: str, **details) -> None:
        entry = {"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "event": event, **details}
        with open(self.log_file, "a") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def say(self, text: str) -> None:
        print(f"{time.strftime('%H:%M:%S')} {text}", flush=True)

    def read_speed(self) -> None:
        """Seconds per call of earlier sessions, and the largest memory of a search."""
        if not self.log_file.exists():
            return
        for line in self.log_file.read_text().splitlines():
            entry = json.loads(line)
            if entry["event"] == "run_end":
                self._add_speed(tuple(entry["group"]), entry["seconds"], entry["new_calls"])
                self.largest = max(self.largest, entry["peak_memory_gb"] * GB)

    def _add_speed(self, group: tuple, seconds: float, calls: int) -> None:
        if calls > 0:
            total = self.speed.setdefault(group, [0.0, 0])
            total[0], total[1] = total[0] + seconds, total[1] + calls

    # ---------------------------------------------------------------- forecast
    @property
    def slots(self) -> int:
        limits, one = self.options["limits"], self.options["per_run"]
        return min(limits[k] // one[k] for k in ("requests", "workers"))

    def seconds_per_call(self) -> dict:
        """Measured speed per group, running searches included."""
        total = {g: list(v) for g, v in self.speed.items()}
        now = time.monotonic()
        for job in self.running:
            calls = job.calls() - job.calls_before
            if calls >= 3:
                entry = total.setdefault(job.group, [0.0, 0])
                entry[0], entry[1] = entry[0] + now - job.started, entry[1] + calls
        return {g: seconds / calls for g, (seconds, calls) in total.items()}

    def forecast(self) -> tuple[float | None, int]:
        """Seconds until the last search ends, and the number of open searches whose setting was not timed yet.

        The open searches are assigned in their order to the next free place. A setting without a measurement
        gets the mean speed of the measured ones, so the first forecasts of a campaign are rough.
        """
        speed, unknown = self.seconds_per_call(), 0
        if not speed:
            return None, len(self.waiting) + len(self.running)
        mean = sum(speed.values()) / len(speed)
        places = []
        for job in [*self.running, *self.waiting]:
            unknown += job.group not in speed
            seconds = max(0, job.budget - job.calls()) * speed.get(job.group, mean)
            if job in self.running or len(places) < self.slots:
                heapq.heappush(places, seconds)
            else:
                heapq.heapreplace(places, places[0] + seconds)
        return max(places, default=0.0), unknown

    def report(self) -> None:
        done = sum(job.finished() for job in self.jobs)
        calls, budget = sum(min(j.calls(), j.budget) for j in self.jobs), sum(j.budget for j in self.jobs)
        seconds, unknown = self.forecast()
        rest = "unknown" if seconds is None else f"about {seconds / 3600:.1f} h" + (
            f" ({unknown} searches in settings that were not timed yet)" if unknown else "")
        self.say(f"{done} of {len(self.jobs)} searches finished, {len(self.running)} running, "
                 f"{calls} of {budget} calls; remaining time {rest}")
        self.log("progress", finished=done, running=[j.name for j in self.running], failed=len(self.failed),
                 calls=calls, budget=budget, remaining_seconds=seconds, not_timed=unknown,
                 memory_available_gb=round(available_memory() / GB, 2))

    # ---------------------------------------------------------------- start and end of a search
    def obstacle(self) -> str:
        """Why no search can start now, or an empty string. The first search of the queue is then ready.

        Searches that survived the end of an earlier session (for example its SIGKILL) count for the limits."""
        busy = sum(job.busy() for job in self.waiting)
        if busy == len(self.waiting):
            return "another process works on every open search"
        if len(self.running) + busy >= self.slots:
            return f"{busy} searches are still executed by processes of an earlier session"
        while self.waiting[0].busy():
            self.waiting.rotate(-1)
        job = self.waiting[0]
        if not server_ready(job.engine):
            return f"no answer from the model server at {job.engine.base_url}"
        memory = self.options["memory_gb"]
        need = max(memory["per_run"] * GB, self.largest)
        free, used = available_memory(), sum(self.memory().values())
        if free - need < memory["available"] * GB:
            return f"{free / GB:.1f} GB free, a search needs {need / GB:.1f} GB and {memory['available']} GB must remain"
        if used + need > memory["project"] * GB:
            return f"the campaign uses {used / GB:.1f} GB of {memory['project']} GB"
        return ""

    def memory(self) -> dict[int, float]:
        usage = group_memory({job.process.pid for job in self.running})
        for job in self.running:
            job.peak = max(job.peak, usage[job.process.pid])
            self.largest = max(self.largest, job.peak)
        return usage

    def start(self, job: Job) -> None:
        job.folder.mkdir(parents=True, exist_ok=True)
        job.calls_before, job.started, job.attempts, job.peak = job.calls(), time.monotonic(), job.attempts + 1, 0.0
        with open(job.folder / "console.txt", "w") as console:
            job.process = subprocess.Popen(
                [sys.executable, str(ROOT / "scripts/run_search.py"), *job.arguments], stdin=subprocess.DEVNULL,
                stdout=console, stderr=subprocess.STDOUT, start_new_session=True)
        self.running.append(job)
        self.log("run_start", run=job.name, pid=job.process.pid, calls=job.calls_before, attempt=job.attempts,
                 memory_available_gb=round(available_memory() / GB, 2))
        self.say(f"start {job.name} (process {job.process.pid}, {job.calls_before} of {job.budget} calls)")

    def collect(self) -> None:
        """Takes note of the searches that have ended and decides what happens to them."""
        for job in list(self.running):
            pid, status, usage = os.wait4(job.process.pid, os.WNOHANG)
            if pid == 0:
                continue
            code = job.process.returncode = os.waitstatus_to_exitcode(status)
            self.running.remove(job)
            new, seconds = job.calls() - job.calls_before, time.monotonic() - job.started
            self._add_speed(job.group, seconds, new)
            outcome = self._decide(job, code, new)
            self.log("run_end", run=job.name, exit_code=code, outcome=outcome, calls=job.calls(), new_calls=new,
                     seconds=round(seconds, 1), cpu_seconds=round(usage.ru_utime + usage.ru_stime, 1),
                     peak_memory_gb=round(job.peak / GB, 3), group=list(job.group),
                     message=self._last_line(job) if outcome in ("failed", "again") else "")
            self.say(f"end {job.name}: {outcome}, {job.calls()} of {job.budget} calls")

    def _decide(self, job: Job, code: int, new: int) -> str:
        if job.finished():
            self.engine_failures = 0
            return "finished"
        if self.stop:
            return "stopped"
        if code == 3:
            return "stopped from outside"
        if code == 4:
            self.engine_failures = 0 if new else self.engine_failures + 1
            job.attempts -= 1
            self.waiting.appendleft(job)
            return "engine_error"
        if code == 5:
            self.failed += [job, *(j for j in self.waiting if j.engine.name == job.engine.name)]
            self.waiting = deque(j for j in self.waiting if j.engine.name != job.engine.name)
            return "cost_cap"
        if job.attempts < ATTEMPTS:
            self.waiting.append(job)
            return "again"
        self.failed.append(job)
        return "failed"

    @staticmethod
    def _last_line(job: Job) -> str:
        lines = (job.folder / "console.txt").read_text(errors="replace").strip().splitlines()
        return lines[-1][:400] if lines else ""

    def end_searches(self) -> None:
        """Asks all searches to stop and ends the ones that do not within the time limit."""
        for job in self.running:
            job.process.send_signal(signal.SIGTERM)
        deadline = time.monotonic() + GRACE
        while self.running and time.monotonic() < deadline:
            self.collect()
            time.sleep(0.2)
        for job in list(self.running):
            try:                                             # the group holds the search and its workers only
                os.killpg(job.process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        while self.running:
            self.collect()
            time.sleep(0.1)

    # ---------------------------------------------------------------- main loop
    def run(self, max_seconds: float | None = None) -> int:
        self.read_speed()
        self.waiting = deque(job for job in self.jobs if not job.finished())
        self.log("campaign_start", options=self.options, searches=len(self.jobs), open=len(self.waiting),
                 pid=os.getpid(), cores=sorted(os.sched_getaffinity(0)))
        self.say(f"{len(self.jobs)} searches, {len(self.waiting)} open, {self.slots} at a time")
        begin = time.monotonic()
        next_report, next_start, next_memory, reason = begin + REPORT, 0.0, begin, ""
        status = "finished"
        try:
            while self.waiting or self.running:
                self.stop = self.stop or self.stop_file.exists() or (
                    max_seconds is not None and time.monotonic() - begin > max_seconds)
                if self.stop:
                    status = "stopped"
                    break
                self.collect()
                if self.engine_failures >= ENGINE_FAILURES:
                    status = "engine_error"
                    break
                now = time.monotonic()
                if self.waiting and len(self.running) < self.slots and now >= next_start:
                    problem = self.obstacle()
                    if problem:
                        next_start = now + RETRY
                        if not reason:
                            self.log("wait", reason=problem)
                            self.say(f"no start: {problem}")
                    else:
                        self.start(self.waiting.popleft())
                        next_start = now + POLL
                    reason = problem
                if now >= next_memory:
                    self.memory()
                    next_memory = now + MEMORY
                if now >= next_report:
                    self.report()
                    next_report = now + REPORT
                time.sleep(POLL)
        finally:
            self.stop = self.stop or bool(self.running)
            self.end_searches()
        if status == "finished" and self.failed:
            status = "failed"
        self.report()
        self.log("campaign_end", status=status, failed=[j.name for j in self.failed],
                 seconds=round(time.monotonic() - begin, 1))
        self.say(f"campaign {status}" + "".join(f"\n  failed: {j.name}: {self._last_line(j)}" for j in self.failed
                                                if (j.folder / "console.txt").exists()))
        return {"finished": 0, "stopped": 3, "engine_error": 4, "failed": 6}[status]


def show_status(campaign: Campaign) -> None:
    campaign.read_speed()
    for job in campaign.jobs:
        state = "finished" if job.finished() else job.summary().get("status", "open" if not job.calls() else "started")
        print(f"{job.name:70s} {state:12s} {job.calls():5d} of {job.budget}")
    campaign.waiting = deque(job for job in campaign.jobs if not job.finished())
    seconds, unknown = campaign.forecast()
    print(f"{len(campaign.jobs)} searches, {len(campaign.waiting)} open, remaining time "
          + ("unknown" if seconds is None else f"about {seconds / 3600:.1f} h, {unknown} searches not timed"))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("campaign", type=Path)
    p.add_argument("--status", action="store_true", help="show the state of all searches")
    p.add_argument("--dry-run", action="store_true", help="show the commands")
    p.add_argument("--max-hours", type=float, help="stop after this time")
    p.add_argument("--folder", type=Path, default=FOLDER, help="folder of the log and of the stop file")
    args = p.parse_args(argv)
    options, jobs = read_campaign(args.campaign)
    campaign = Campaign(args.campaign.stem, options, jobs, args.folder)
    if args.status:
        show_status(campaign)
        return 0
    if args.dry_run:
        for job in jobs:
            print("run_search.py", *(a.removeprefix(f"{ROOT}/") for a in job.arguments))
        print(f"{len(jobs)} searches, {sum(j.budget for j in jobs)} calls, {campaign.slots} at a time")
        return 0
    args.folder.mkdir(parents=True, exist_ok=True)
    with open(args.folder / f"{campaign.name}.lock", "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"the campaign {campaign.name} is running already") from None
        campaign.stop_file.unlink(missing_ok=True)

        def on_signal(number, frame):
            campaign.stop = True

        signal.signal(signal.SIGINT, on_signal)
        signal.signal(signal.SIGTERM, on_signal)
        return campaign.run(args.max_hours * 3600 if args.max_hours else None)


if __name__ == "__main__":
    sys.exit(main())
