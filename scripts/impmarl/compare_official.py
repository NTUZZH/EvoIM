"""Same episodes in the official environments and in the batched simulator, for all 30 settings and four rules.

Writes the largest absolute difference of the cost per episode and both means to
``results/reference/impmarl_official_check.csv``. The rules are the expert heuristic, two rules with thresholds and
rankings on many features, and a rule that inspects all components in every step and never repairs.

The risk cost of the benchmark has a jump where the system failure probability before and after a step are equal.
If both values are equal up to rounding, the two programs can take different branches. The difference is then
10,000 times the failure probability; it was 1e-9 at a probability of 3e-13 in the largest case found.

``--part i/m`` selects every m-th setting, so that several processes can share the work.
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests"))
from impmarl_tools import RULE_RANKING, RULE_THRESHOLD  # noqa: E402

from evoim.evaluator import evaluate  # noqa: E402
from evoim.official import evaluate_official  # noqa: E402
from evoim.settings import IMP_MARL, get_setting  # noqa: E402

INSPECT_ALL = """PARAMS = {}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    return np.full(pf.shape, INSPECT), pf
"""

parser = argparse.ArgumentParser()
parser.add_argument("--small", type=int, default=300, help="episodes in small settings")
parser.add_argument("--large", type=int, default=60, help="episodes in large settings")
parser.add_argument("--part", default="0/1")
parser.add_argument("--out", default="results/reference/impmarl_official_check.csv")
args = parser.parse_args()
part, parts = map(int, args.part.split("/"))

rows = []
for name in IMP_MARL[part::parts]:
    s = get_setting(name)
    episodes = args.small if s.size_class == "small" else args.large
    for label, text in (("expert", s.heuristic), ("threshold", RULE_THRESHOLD), ("ranking", RULE_RANKING),
                        ("inspect_all", INSPECT_ALL)):
        begin = time.process_time()
        official = evaluate_official(text, None, name, episodes, "score")
        seconds = time.process_time() - begin
        ours = evaluate(text, None, s.make_env(), episodes, "score").cost
        rows.append({"setting": name, "rule": label, "episodes": episodes,
                     "max_abs_difference": f"{np.abs(official.cost - ours).max():.2e}",
                     "mean_official": round(official.mean, 6), "se_official": round(official.se, 6),
                     "mean_batched": round(float(ours.mean()), 6),
                     "official_ms_per_episode": round(1e3 * seconds / episodes, 2)})
        print(rows[-1], flush=True)
path = Path(args.out)
path.parent.mkdir(parents=True, exist_ok=True)
with path.open("w", newline="") as f:
    writer = csv.DictWriter(f, rows[0])
    writer.writeheader()
    writer.writerows(rows)
