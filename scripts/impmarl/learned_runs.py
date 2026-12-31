"""Precision and training effort of the published learned policies of IMP-MARL (Zenodo record 8032339).

    python scripts/impmarl/learned_runs.py

Writes ``results/reference/impmarl_learned_runs.csv`` with one row per published test run. The run logs hold, for
every checkpoint, the mean and the standard deviation of the returns of 10,000 test episodes
(``test_return_mean`` and ``test_return_std``; ``episode_runner.py`` of the benchmark writes both after
``test_nepisode`` episodes). The table keeps the checkpoint with the lowest mean cost, as follows:

* ``cost``, ``sd``, ``se``: mean, standard deviation and standard error of the episode cost of this checkpoint;
* ``episodes``, ``checkpoints``: test episodes per checkpoint and number of checkpoints;
* ``train_steps``: environment steps of the training run (``t_max``);
* ``train_hours``: time from the start of the training run to its last sign of life in the log.

The script stops when a cost differs from ``impmarl_runs_*.csv``, the table on which the reference values rest.
"""
import csv
import io
import json
import math
import re
import zipfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "data/raw/zenodo_8032339/MARL_logs.zip"
REFERENCE = ROOT / "results/reference"
FAMILIES = ("owf", "struct_uc", "struct_c")
SETTING = re.compile(r"_(?P<family>owf_sarl|owf|structsarl_uc|structsarl_c|struct_uc|struct_c)_(?P<n>\d+)"
                     r"(?P<campaign>_cc_True)?_(?P<seed>\d+)__")


def values(log: dict, key: str) -> list[float]:
    return [float(x["value"] if isinstance(x, dict) else x) for x in log[key]]


def describe(folder: str) -> tuple[str, str, int]:
    """Setting, method and seed of a run folder."""
    m, method = SETTING.search(folder), re.match(r"(?:test_10000_)?([a-z]+)_", folder)[1]
    family = m["family"].replace("sarl", "").rstrip("_")                # DQN runs use other folder names
    return f"{family}_{m['n']}{'_cc' if m['campaign'] else ''}", method, int(m["seed"])


def main() -> None:
    csv.field_size_limit(10 ** 7)
    known = {}
    for family in FAMILIES:
        with (REFERENCE / f"impmarl_runs_{family}.csv").open(newline="") as handle:
            known.update({row["path"]: float(row["cost_best"]) for row in csv.DictReader(handle)})
    rows = []
    with zipfile.ZipFile(ARCHIVE) as outer:
        for family in FAMILIES:
            with zipfile.ZipFile(io.BytesIO(outer.read(f"MARL_logs/{family}.zip"))) as logs:
                rows += read_family(logs, known)
    path = REFERENCE / "impmarl_learned_runs.csv"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, rows[0])
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: (r["setting"], r["method"], r["seed"])))
    print(f"{len(rows)} runs, {len({r['setting'] for r in rows})} settings, "
          f"{sum(r['train_hours'] == '' for r in rows)} without a training time -> {path.relative_to(ROOT)}")


def read_family(logs: zipfile.ZipFile, known: dict) -> list[dict]:
    names = {name for name in logs.namelist() if not name.startswith("__MACOSX/")}
    training = {}
    for name in names:
        if "/train/" in name and name.endswith("run.json"):
            run = json.loads(logs.read(name))
            begin, end = (datetime.fromisoformat(run[k]) for k in ("start_time", "heartbeat"))
            training[name.split("/")[-2]] = (end - begin).total_seconds() / 3600
    rows = []
    for name in sorted(n for n in names if "/test/" in n and n.endswith("info.json")):
        log, folder = json.loads(logs.read(name)), name.split("/")[-2]
        config = json.loads(logs.read(name.replace("info.json", "config.json")))
        mean, sd = values(log, "test_return_mean"), values(log, "test_return_std")
        if len(mean) != len(sd):
            raise ValueError(f"{name}: {len(mean)} means and {len(sd)} standard deviations")
        best = max(range(len(mean)), key=mean.__getitem__)
        if not math.isclose(-mean[best], known[name], rel_tol=1e-12):
            raise ValueError(f"{name}: cost {-mean[best]} instead of {known[name]}")
        setting, method, seed = describe(folder)
        source = config["checkpoint_path"].rstrip("/").split("/")[-1]
        hours = training.get(source)
        rows.append({"setting": setting, "method": method, "seed": seed, "cost": -mean[best], "sd": round(sd[best], 6),
                     "se": round(sd[best] / math.sqrt(config["test_nepisode"]), 6),
                     "episodes": config["test_nepisode"], "checkpoints": len(mean), "train_steps": config["t_max"],
                     "train_hours": "" if hours is None else round(hours, 3)})
    return rows


if __name__ == "__main__":
    main()
