"""Reference costs of the wind farm settings, one row per setting and accounting.

Without campaign cost the turbines of a farm share nothing, so that bounds and estimates of a farm are the values of
one turbine times the number of turbines. With campaign cost, the lower bound of a farm of N turbines comes from the
turbine that pays the share 5 / N; an upper bound is given for one turbine only.

Input: the files ``b9_turbine.json`` (exact recursion, official accounting without campaign cost),
``b9_turbine_cc_<N>.json`` (the same with campaign cost, if present) and ``b9_policies.csv``. Output: ``b9.csv``. The
column ``upper_kind`` tells whether the upper bound is an exact expected cost or a simulated mean with its standard
error; ``estimate`` is the value on the grid of the simulated policy, which is no bound.

    python scripts/baselines/table_b9.py --folder results/baselines
"""
import argparse
import csv
import json
from pathlib import Path

FARMS = (1, 2, 5, 25, 50)
COLUMNS = ("setting", "accounting", "lower", "upper", "upper_kind", "upper_se", "gap_percent", "estimate")


def bounds(path: Path):
    """Bounds at step 0, or None if the recursion has not reached it."""
    if not path.exists():
        return None
    return json.loads(path.read_text())["steps"].get("0")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", required=True)
    folder = Path(parser.parse_args().folder)
    policies = {}
    if (folder / "b9_policies.csv").exists():
        with (folder / "b9_policies.csv").open(newline="") as f:
            policies = {(r["accounting"], r["campaign_cost"] == "1"): r for r in csv.DictReader(f)}
    rows = []
    for accounting in ("official", "per_level"):
        for campaign in (False, True):
            policy = policies.get((accounting, campaign))
            for n in FARMS:
                row = dict.fromkeys(COLUMNS, "")
                row.update(setting=f"owf_{n}" + "_cc" * campaign, accounting=accounting)
                exact = None
                if accounting == "official":
                    exact = bounds(folder / (f"b9_turbine_cc_{n}.json" if campaign else "b9_turbine.json"))
                if exact:
                    row["lower"] = n * exact["lower"]
                    if not campaign:
                        row.update(upper=n * exact["upper"], upper_kind="exact", upper_se=0.0)
                if policy and (n == 1 or not campaign):
                    row["estimate"] = n * float(policy["estimate"])
                    if row["upper"] == "":
                        row.update(upper=n * float(policy["cost"]), upper_kind="simulated",
                                   upper_se=n * float(policy["se"]))
                if row["lower"] != "" and row["upper"] != "":
                    row["gap_percent"] = round(100 * (row["upper"] / row["lower"] - 1), 6) + 0.0
                if row["lower"] != "" or row["upper"] != "":
                    rows.append({k: f"{v:.6g}" if isinstance(v, float) else v for k, v in row.items()})
    with (folder / "b9.csv").open("w", newline="") as f:
        table = csv.DictWriter(f, COLUMNS)
        table.writeheader()
        table.writerows(rows)
    print(*(" ".join(f"{k} {v}" for k, v in r.items() if v != "") for r in rows), sep="\n")


if __name__ == "__main__":
    main()
