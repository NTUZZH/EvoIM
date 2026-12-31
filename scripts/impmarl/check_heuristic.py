"""Cost of the expert heuristic in all IMP-MARL settings against the published values.

Writes ``results/reference/impmarl_heuristic_check.csv`` with two versions of the heuristic. They differ in the
order of components with exactly equal failure beliefs:

* ``cost``: the policy program of the registry; equal beliefs are ordered by component index;
* ``cost_np``: the order of ``numpy.argsort`` with its default algorithm, as in the code of the benchmark.

The order matters only where a part of unlike components is inspected (``owf_25_cc`` and ``owf_50_cc``).
The published values are means over 10,000 episodes simulated by the benchmark authors (readme of Zenodo record
8032339); their standard errors are not given. The columns ``z`` divide the difference by our standard error, the
columns ``z_joint`` by the standard error of a difference of two means with the same number of episodes.
"""
import argparse
import csv
import math
from pathlib import Path

import numpy as np

from evoim.evaluator import evaluate
from evoim.settings import IMP_MARL, get_setting

BLOCK = 1_000


def heuristic_numpy_order(setting, episodes: int, stream: str) -> np.ndarray:
    """Cost per episode with the action selection of the benchmark code."""
    env = setting.make_env()
    interval, count = setting.expert_constants["interval"], setting.expert_constants["count"]
    costs = []
    for first in range(0, episodes, BLOCK):
        env.reset(min(BLOCK, episodes - first), stream, first)
        cost = np.zeros(env.episodes)
        while not env.done:
            assets, _ = env.features()
            pf = assets["pf"]
            action = np.zeros(pf.shape, dtype=np.int64)
            if env.t > 0 and env.t % interval == 0:
                for e in range(env.episodes):
                    action[e, (-pf[e]).argsort()[:count]] = 1
            action[assets["last_outcome"] == 1] = 2
            cost += sum(env.step(action).values())
        costs.append(cost)
    return np.concatenate(costs)


parser = argparse.ArgumentParser()
parser.add_argument("--episodes", type=int, default=10_000)
parser.add_argument("--stream", default="score", choices=["search", "score"])
parser.add_argument("--out", default="results/reference/impmarl_heuristic_check.csv")
args = parser.parse_args()

rows = []
for name in IMP_MARL:
    s = get_setting(name)
    published = s.reference["heuristic"]
    row = {"setting": name, "interval": s.expert_constants["interval"], "count": s.expert_constants["count"],
           "episodes": args.episodes, "stream": args.stream, "published": round(published, 4)}
    for suffix, cost in (("", evaluate(s.heuristic, None, s.make_env(), args.episodes, args.stream).cost),
                         ("_np", heuristic_numpy_order(s, args.episodes, args.stream))):
        mean, se = cost.mean(), cost.std(ddof=1) / math.sqrt(cost.size)
        row.update({f"cost{suffix}": round(mean, 4), f"se{suffix}": round(se, 4),
                    f"z{suffix}": round((mean - published) / se, 2),
                    f"z_joint{suffix}": round((mean - published) / se / math.sqrt(2), 2)})
    rows.append(row)
    print("{setting:18s} published {published:9.3f} | {cost:9.3f} +- {se:5.3f}  z {z:5.2f}  joint {z_joint:5.2f} | numpy "
          "order {cost_np:9.3f} +- {se_np:5.3f}  z {z_np:5.2f}  joint {z_joint_np:5.2f}".format(**row), flush=True)
for column in ("z_joint", "z_joint_np"):
    z = np.array([row[column] for row in rows])
    print(f"{column}: mean {z.mean():.2f}, sum of squares {np.sum(z ** 2):.1f} over {z.size} settings, largest "
          f"{np.abs(z).max():.2f}, beyond 2: {(np.abs(z) > 2).sum()}")
path = Path(args.out)
path.parent.mkdir(parents=True, exist_ok=True)
with path.open("w", newline="") as f:
    writer = csv.DictWriter(f, rows[0])
    writer.writeheader()
    writer.writerows(rows)
