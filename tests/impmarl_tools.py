"""Recorded transitions of the official IMP-MARL environments and small helpers for the tests."""
from dataclasses import dataclass

import numpy as np

from evoim.official import official_classes
from evoim.settings import get_setting

Struct, Struct_owf = official_classes()


@dataclass
class Record:
    """Arrays with the axes step, episode, component; ``cost`` has the axes step, episode."""
    action: np.ndarray
    outcome: np.ndarray
    cost: np.ndarray
    pf: np.ndarray                  # one step more than the actions
    belief_mean: np.ndarray
    age: np.ndarray
    alpha: np.ndarray | None


def official(name, farm_class=Struct_owf):
    s = get_setting(name)
    if s.family == "owf":
        return farm_class({"n_owt": s.units, "lev": 3, "discount_reward": s.discount, "campaign_cost": s.campaign_cost})
    return Struct({"n_comp": s.n, "k_comp": s.k, "discount_reward": s.discount, "env_correlation": s.correlated,
                   "campaign_cost": s.campaign_cost})


def record(name, episodes, seed=0, env=None):
    """Run the official environment under random actions; the shares of the actions differ between episodes."""
    s = get_setting(name)
    env = env or official(name)
    farm, T, n = s.family == "owf", s.horizon, s.n
    rng = np.random.default_rng(seed)
    np.random.seed(seed)
    r = Record(np.zeros((T, episodes, n), int), np.zeros((T, episodes, n), int), np.zeros((T, episodes)),
               np.zeros((T + 1, episodes, n)), np.zeros((T + 1, episodes, n)), np.zeros((T + 1, episodes, n), int),
               np.zeros((T + 1, episodes, 80)) if s.correlated else None)

    def note(t, e):
        b = env.damage_proba[:, :-1].reshape(n, -1) if farm else env.damage_proba
        r.pf[t, e] = b[:, -1]
        r.belief_mean[t, e] = b @ np.arange(b.shape[1]) / (b.shape[1] - 1)
        r.age[t, e] = env.d_rate[:, :-1].reshape(n) if farm else env.d_rate[:, 0]
        if s.correlated:
            r.alpha[t, e] = env.alphas

    for e in range(episodes):
        inspect, repair, react = rng.choice([0.05, 0.2, 0.5]), rng.choice([0.0, 0.02, 0.1]), rng.choice([0.0, 0.5, 1.0])
        env.reset()
        note(0, e)
        for t in range(T):
            u = rng.random(n)
            a = np.where(u < repair, 2, np.where(u < repair + inspect, 1, 0))
            if t > 0:
                a[(r.outcome[t - 1, e] == 1) & (rng.random(n) < react)] = 2
            _, reward, _, info = env.step(dict(zip(env.agent_list, a.tolist())))
            r.action[t, e], r.cost[t, e] = a, -reward["agent_0"]
            # the correlated system reports 0 instead of 2 for components that were not inspected
            r.outcome[t, e] = np.where(a == 1, info[:, :-1].reshape(n) if farm else info["inspection"], 2)
            note(t + 1, e)
    return r


def run(env, decide, episodes, stream="search", first=0, keep_outcomes=False):
    """Cost per episode of ``decide(assets, system, t) -> action``; optionally the outcomes (step, episode, n)."""
    env.reset(episodes, stream, first)
    cost, outcomes = np.zeros(episodes), []
    while not env.done:
        assets, system = env.features()
        cost += sum(env.step(decide(assets, system, env.t)).values())
        outcomes.append(env.beliefs.outcome.copy())
    return (cost, np.array(outcomes)) if keep_outcomes else cost


# two arbitrary rules that use many features and create many different histories
RULE_THRESHOLD = """PARAMS = {
    "tau":    (2e-4, 1e-6, 1e-1, "log"),
    "repair": (2e-2, 1e-6, 1.0, "log"),
    "period": (2, 1, 6, "int"),
}

def policy(assets, system, t, memory, c):
    action = np.where((assets["pf"] > c["tau"]) & (t % c["period"] == 0), INSPECT, NO_ACTION)
    detected = memory.get("found", assets["last_outcome"] == 1) | (assets["last_outcome"] == 1)
    memory["found"] = detected & (assets["steps_since_repair"] > 0)
    action = np.where(detected & (assets["pf_next"] > c["repair"]), REPAIR, action)
    return action, assets["pf"]
"""

RULE_RANKING = """PARAMS = {
    "p_min":  (0.02, 1e-6, 1.0, "log"),
    "damage": (0.6, 1e-3, 1.0, "log"),
    "m":      (3, 1, 9, "int"),
}

def policy(assets, system, t, memory, c):
    score = assets["importance"] * assets["pf_next"]
    due = (assets["p_detect"] > c["p_min"]) & (assets["steps_since_inspection"] > 1)
    action = np.where(top(score, c["m"]) & due, INSPECT, NO_ACTION)
    action = np.where((assets["last_outcome"] == 1) & (assets["cond_mean"] > c["damage"]), REPAIR, action)
    action = np.where((system["pf_sys"] > c["p_min"]) & (score >= system_max(score)), REPAIR, action)
    return action, score
"""
