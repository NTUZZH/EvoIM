"""Functions that the sandbox tests run inside the worker process."""
import os
import subprocess
import time

from evoim.sandbox import Guard, Limits


def echo(value):
    return value, os.getpid()


def fail():
    raise KeyError("an error of the evaluator itself")


def forbidden(action):
    """Try an operation while the guard is active, as if a rule had escaped the syntax-tree check."""
    with Guard(Limits()):
        if action == "read":
            open("/etc/hostname").read()
        elif action == "process":
            subprocess.run(["true"])
        elif action == "import":
            import wave  # noqa: F401
        elif action == "evaluate":
            eval("1 + 1")
        elif action == "remove":
            os.remove("/nonexistent")
    return "not stopped"


def wait_or_work(seconds, work):
    """Spend time under a limit of 0.3 seconds per call, idle or busy."""
    with Guard(Limits(call_seconds=0.3)):
        end = time.monotonic() + seconds
        if not work:
            time.sleep(seconds)
        while time.monotonic() < end:
            pass
    return "not stopped"


def read_after_guard():
    with Guard(Limits()):
        pass
    with open("/proc/self/statm") as f:
        return len(f.read()) > 0
