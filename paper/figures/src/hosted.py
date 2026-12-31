"""Costs of the searches with the two hosted models on the test stream."""
import pandas as pd


def read_hosted(path):
    """Table of engines_final.csv; ends with the names of the searches whose reported rule has no record of the final evaluation."""
    if not path.exists():
        raise SystemExit(f"{path} does not exist; write it with scripts/main/summarize_final.py")
    runs = pd.read_csv(path)
    missing = runs.folder[runs.fresh_cost.isna()]
    if len(missing):
        raise SystemExit(f"{path}: {len(missing)} of {len(runs)} searches have no record of the test stream:\n  " + "\n  ".join(missing))
    return runs
