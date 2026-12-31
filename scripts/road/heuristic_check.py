"""Reproduce the published returns of the expert heuristic on the road networks.

    python scripts/road/heuristic_check.py --episodes 10000 100000 --out results/reference/road_heuristic_check.csv
    python scripts/road/heuristic_check.py --backend official --episodes 10000 --settings Cologne-v1 --out ...

Several numbers of episodes give one row each; the smaller sets are the first episodes of the larger ones.

Rows of the output:

* ``expert_heuristic``: H_PS as a rule with the dispatcher of ``evoim/envs/road.py``;
* ``expert_heuristic_official_selection`` (simulator and settings with a budget only): H_PS with the selection
  of the official evaluation script. That script takes the counter of worst observations from the previous step,
  so it learns of a forced replacement one step late;
* ``always_routine``, ``random_actions``, ``always_minor_repair``: the uninformed policies of
  Table 22 of the benchmark paper, without a dispatcher, so the environment drops requests at random.

Published values: Tables 1 and 22 of arXiv 2612.32677. Costs are positive.
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from evoim.envs import road  # noqa: E402
from evoim.envs.road_settings import EXPERT  # noqa: E402
from evoim.evaluator import evaluate  # noqa: E402
from evoim.settings import get_setting  # noqa: E402

# expected return of H_PS and its 95% interval in percent (Table 1)
PUBLISHED = {
    "ToyExample-v2": (-473.98e6, -0.60, 0.65), "ToyExample-v2-unconstrained": (-137.06e6, -0.40, 0.37),
    "Cologne-v1-critical-budget": (-17.03e9, -0.27, 0.26), "Cologne-v1": (-12.53e9, -0.34, 0.33),
    "Cologne-v1-moderate-budget": (-5.78e9, -0.57, 0.61), "Cologne-v1-unconstrained": (-3.85e9, -0.20, 0.21),
    "CologneBonnDusseldorf-v1": (-43.81e9, -0.26, 0.28),
    "CologneBonnDusseldorf-v1-unconstrained": (-14.67e9, -0.15, 0.16)}
# expected return in 1e9 of the uninformed policies: routine, random actions, minor repair (Table 22)
UNINFORMED = {
    "ToyExample-v2": (-1.08, -0.91, -0.91), "ToyExample-v2-unconstrained": (-1.08, -0.61, -1.48),
    "Cologne-v1-critical-budget": (-30.97, -27.19, -27.18), "Cologne-v1": (-30.97, -25.80, -25.74),
    "Cologne-v1-moderate-budget": (-30.97, -23.38, -22.72), "Cologne-v1-unconstrained": (-30.97, -17.58, -37.31),
    "CologneBonnDusseldorf-v1": (-114.02, -100.67, -100.34),
    "CologneBonnDusseldorf-v1-unconstrained": (-114.02, -83.86, -143.19)}


def official_selection(env):
    """H_PS and the budget selection of ``heuristic_evaluation_road_env.py``, for one step."""
    net, t = env.network, env.t
    _, interval, threshold, top_k, field = EXPERT[env.name]
    request = np.where(env._obs >= threshold, 2, 1 if t % interval == 0 else 0)
    if top_k is None:
        return request
    forced = env._worst_count > net.worst_limit                  # counter of the previous step
    request = np.where(forced, 0, request).astype(np.int8)
    values = net.initial_volume if field == "traffic" else -net.length
    priority = np.where(forced, -np.inf, values)
    action = road.dispatch(net, request, priority, env._budget, t, forced, margin=0.0)
    if net.steps_until_renewal(t) > 1:
        order = np.argsort(-priority, axis=1, kind="stable")
        position = np.empty_like(order)
        np.put_along_axis(position, order, np.arange(env.n)[None], axis=1)
        action = np.where(position < top_k, action, 0)
    return action


def simulate(env, decide, episodes, stream, batch):
    """Run a decision function without the dispatcher."""
    totals = []
    for first in range(0, episodes, batch):
        env.reset(min(batch, episodes - first), stream, first)
        cost = 0.0
        while not env.done:
            cost = cost + sum(env.step(decide(env), dispatcher=False).values())
        totals.append(cost)
    return np.concatenate(totals)


def interval_of_mean(cost, resamples=10_000):
    """95% bootstrap interval of the mean."""
    rng = np.random.default_rng(0)
    means = np.concatenate([cost[rng.integers(0, cost.size, (20, cost.size))].mean(axis=1)
                            for _ in range(resamples // 20)])
    return np.quantile(means, [0.025, 0.975])


def heuristic_row(name, policy, cost, seconds, parts=None):
    published, low, high = PUBLISHED[name]
    mean, se = cost.mean(), cost.std(ddof=1) / np.sqrt(cost.size)
    lower, upper = interval_of_mean(cost)
    published_low, published_high = -published * (1 - high / 100), -published * (1 - low / 100)
    published_se = (published_high - published_low) / (2 * 1.96)
    row = {"setting": name, "policy": policy, "episodes": cost.size, "cost_mean": mean, "cost_se": se,
           "ci_low": lower, "ci_high": upper, "cost_sd": cost.std(ddof=1), "published_cost": -published,
           "published_ci_low": published_low, "published_ci_high": published_high,
           "difference_percent": 100 * (mean / -published - 1),
           "z": (mean + published) / np.hypot(se, published_se),
           "inside_published_ci": bool(published_low <= mean <= published_high), "cpu_seconds": seconds}
    row.update({part: (parts or {}).get(part) for part in ("inspection", "repair", "replace", "travel_time",
                                                           "terminal")})
    return row


def uninformed_rows(name, env, episodes, batch):
    n = env.n
    rng = np.random.default_rng(1)
    policies = {"always_routine": lambda e: np.zeros((e.episodes, n), dtype=np.int8),
                "random_actions": lambda e: rng.integers(0, 3, (e.episodes, n), dtype=np.int8),
                "always_minor_repair": lambda e: np.full((e.episodes, n), 2, dtype=np.int8)}
    for (policy, decide), published in zip(policies.items(), UNINFORMED[name]):
        start = time.process_time()
        cost = simulate(env, decide, episodes, "score", batch)
        mean, se = cost.mean(), cost.std(ddof=1) / np.sqrt(cost.size)
        yield {"setting": name, "policy": policy, "episodes": cost.size, "cost_mean": mean, "cost_se": se,
               "cost_sd": cost.std(ddof=1), "published_cost": -published * 1e9,
               "difference_percent": 100 * (mean / (-published * 1e9) - 1),
               "cpu_seconds": time.process_time() - start}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--settings", nargs="*", default=list(PUBLISHED))
    parser.add_argument("--episodes", type=int, nargs="+", default=[10_000])
    parser.add_argument("--uninformed", type=int, default=1_000, help="episodes of the uninformed policies, 0 to skip")
    parser.add_argument("--backend", choices=("simulator", "official"), default="simulator")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for name in args.settings:
        setting = get_setting(name)
        batch = max(1, 20_000 // setting.n)
        if args.backend == "official":
            from evoim.envs.road_official import OfficialRoadEnv
            env = OfficialRoadEnv(name)
        else:
            env = setting.make_env()
        before = len(rows)
        for episodes in args.episodes:
            start = time.process_time()
            result = evaluate(setting.heuristic, None, env, episodes, "score")
            rows.append(heuristic_row(name, "expert_heuristic", result.cost, time.process_time() - start,
                                      result.parts))
            if args.backend == "simulator" and env.network.constrained:
                start = time.process_time()
                cost = simulate(env, official_selection, episodes, "score", batch)
                rows.append(heuristic_row(name, "expert_heuristic_official_selection", cost,
                                          time.process_time() - start))
        if args.uninformed:
            rows.extend(uninformed_rows(name, env, args.uninformed, batch))
        for row in rows[before:]:
            print({k: f"{v:.5g}" if isinstance(v, float) else v for k, v in row.items() if v is not None}, flush=True)
    with args.out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, max(rows, key=len).keys())
        writer.writeheader()
        writer.writerows({k: f"{v:.8g}" if isinstance(v, float) else v for k, v in row.items()} for row in rows)


if __name__ == "__main__":
    main()
