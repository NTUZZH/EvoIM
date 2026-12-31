"""Worker process for untrusted programs, with a time limit and a memory limit per call of the rule.

Three barriers protect the machine from a faulty or hostile program:

1. the syntax-tree check of ``evoim/program.py``, before anything is executed;
2. limits of the operating system around every call of ``policy`` in the worker: a timer that ends the
   process when one call needs too much computing time, and a ceiling on the additional address space. The
   timer counts computing time and not wall-clock time, so the verdict on a rule does not depend on the load of
   the machine; ``Worker.run`` limits the wall-clock time of the whole evaluation;
3. an audit hook in the worker that refuses file, process, network, import and compile events while a call
   of ``policy`` is active.

The parent talks to the worker through a pipe and starts a new worker when the old one has ended.
"""

from __future__ import annotations

import importlib
import os
import resource
import signal
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass
from multiprocessing.connection import Connection, Pipe
from pathlib import Path

from evoim.program import ProgramError

_PAGE = os.sysconf("SC_PAGE_SIZE")
_BLOCKED = ("open", "os.", "subprocess.", "socket.", "import", "exec", "compile", "ctypes.", "shutil.",
            "pty.", "fcntl.", "mmap.", "pickle.", "code.__new__", "function.__new__", "sys._getframe",
            "sys.settrace", "sys.setprofile", "gc.", "tempfile.", "glob.", "urllib.", "ftplib.", "http.")
_THREADS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS")


class WorkerFailure(RuntimeError):
    """The worker failed for a reason that is not the program under test."""


@dataclass(frozen=True)
class Limits:
    """Limits of one call of ``policy`` inside the worker."""

    call_seconds: float = 5.0            # computing time
    memory_mb: float = 512.0


class Guard:
    """Applies ``Limits`` around calls of a rule. Only for use inside the worker process."""

    active = False

    def __init__(self, limits: Limits):
        self.seconds = limits.call_seconds
        with open("/proc/self/statm") as f:
            used = int(f.read().split()[0]) * _PAGE
        self.hard = resource.getrlimit(resource.RLIMIT_AS)[1]
        self.ceiling = used + int(limits.memory_mb * 2 ** 20)

    def __enter__(self):
        resource.setrlimit(resource.RLIMIT_AS, (self.ceiling, self.hard))
        signal.setitimer(signal.ITIMER_PROF, self.seconds)
        Guard.active = True

    def __exit__(self, *_):
        Guard.active = False
        signal.setitimer(signal.ITIMER_PROF, 0.0)
        resource.setrlimit(resource.RLIMIT_AS, (self.hard, self.hard))
        return False


def _audit(event, _args):
    if Guard.active and event.startswith(_BLOCKED):
        raise ProgramError("interface", f"the rule tried an operation that is not allowed ({event})")


def _serve(connection):
    """Main loop of the worker: receive (function, args, kwargs), run it, send the result back."""
    signal.signal(signal.SIGPROF, signal.SIG_DFL)           # the default action ends the process
    sys.addaudithook(_audit)
    while True:
        try:
            name, args, kwargs = connection.recv()
        except EOFError:
            return
        try:
            module, function = name.split(":")
            answer = ("result", getattr(importlib.import_module(module), function)(*args, **kwargs))
        except ProgramError as err:
            answer = ("program", (err.kind, err.message))
        except Exception:
            answer = ("error", traceback.format_exc())
        try:
            connection.send(answer)
        except (BrokenPipeError, OSError):
            return


class Worker:
    """One worker process. ``run`` calls a function given as ``"module:function"`` in it."""

    def __init__(self):
        self._process = None
        self._connection = None

    def _start(self):
        ours, theirs = Pipe()
        root = str(Path(__file__).resolve().parents[1])
        path = [root] + [p for p in sys.path if p and p != root]
        env = {k: v for k, v in os.environ.items() if not k.endswith("_API_KEY")}   # rules never see a key
        env["PYTHONPATH"] = os.pathsep.join(path)
        env.update({name: "1" for name in _THREADS})
        self._process = subprocess.Popen(
            [sys.executable, "-m", "evoim.sandbox", str(theirs.fileno())],
            pass_fds=[theirs.fileno()], stdin=subprocess.DEVNULL, env=env)
        theirs.close()
        self._connection = ours

    @property
    def pid(self):
        return self._process.pid if self._process else None

    def run(self, function: str, *args, timeout: float | None = None, **kwargs):
        """Return the result, or raise ``ProgramError`` when the program under test is at fault."""
        if self._process is None or self._process.poll() is not None:
            self.close()
            self._start()
        self._connection.send((function, args, kwargs))
        end = None if timeout is None else time.monotonic() + timeout
        while not self._connection.poll(1.0 if end is None else max(0.0, min(1.0, end - time.monotonic()))):
            if end is not None and time.monotonic() >= end:
                self.close()
                raise ProgramError("time", f"the evaluation took longer than {timeout:.0f} seconds")
        try:
            kind, value = self._connection.recv()
        except (EOFError, ConnectionResetError):
            code = self._process.wait()
            self.close()
            if code == -signal.SIGPROF:
                raise ProgramError("time", "one call of policy exceeded the time limit") from None
            if code in (-signal.SIGKILL, -signal.SIGSEGV, -signal.SIGABRT, -signal.SIGBUS):
                raise ProgramError("memory", "the rule ended the evaluation process "
                                             "(memory limit or crash)") from None
            raise WorkerFailure(f"the worker ended with code {code}") from None
        if kind == "program":
            raise ProgramError(*value)
        if kind == "error":
            raise WorkerFailure(value)
        return value

    def close(self):
        if self._connection is not None:
            self._connection.close()
        if self._process is not None and self._process.poll() is None:
            self._process.kill()
            self._process.wait()
        self._process = self._connection = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


if __name__ == "__main__":
    # Imported under its own name, so that ``Guard`` exists once in the process.
    from evoim import sandbox

    sandbox._serve(Connection(int(sys.argv[1])))
