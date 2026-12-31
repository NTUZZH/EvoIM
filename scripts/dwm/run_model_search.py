"""Runs the searches in estimated models, at most two at a time, in the order given; continues unfinished ones.

    python scripts/dwm/run_model_search.py --root runs/dwm_search --last-start 15:45 \
        --jobs owf_1:1000:31 struct_uc_5:1000:31
"""
import argparse
import json
import resource
import subprocess
import sys
import time
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--jobs", nargs="+", required=True, help="setting:records:seed")
    p.add_argument("--slots", type=int, default=2)
    p.add_argument("--requests", type=int, default=2)
    p.add_argument("--calls", type=int, default=200)
    p.add_argument("--last-start", default="23:59", help="no search starts after this local time")
    a = p.parse_args()
    waiting, running = list(a.jobs), {}
    while waiting or running:
        for job in [j for j, (q, *_) in running.items() if q.poll() is not None]:
            q, start = running.pop(job)
            print(time.strftime("%H:%M:%S"), "end", job, "code", q.returncode, f"{time.time() - start:.0f} s", flush=True)
        while waiting and len(running) < a.slots and time.strftime("%H:%M") < a.last_start:
            job = waiting.pop(0)
            setting, records, seed = job.split(":")
            runs = a.root / f"n{records}"
            done = runs / f"{setting}__small__full__gemma-4-12b__s{seed}/summary.json"
            if done.exists() and json.loads(done.read_text())["status"] == "finished":
                continue
            log = open(a.root / f"logs/{setting}_n{records}_s{seed}.log", "a")
            q = subprocess.Popen([sys.executable, "scripts/run_search.py", "--setting", setting, "--seed", seed, "--profile", "small",
                                  "--calls", str(a.calls), "--requests", str(a.requests), "--workers", "1", "--engine",
                                  "configs/engines/gemma.yaml", "--search", str(a.root / f"inputs/{setting}_n{records}_d1/search.yaml"),
                                  "--runs", str(runs)], stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
            running[job] = q, time.time()
            print(time.strftime("%H:%M:%S"), "start", job, "pid", q.pid, flush=True)
        if not running and time.strftime("%H:%M") >= a.last_start:
            break
        time.sleep(3)
    print("not started:", *(waiting or ["none"]), "| CPU s of all searches",
          round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime + resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime))


if __name__ == "__main__":
    main()
