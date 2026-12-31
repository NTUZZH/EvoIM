# setting owf_1_per_level, cost 50.7858 (standard error 0.1) on the fresh episodes
PARAMS = {
    # name: (value, low, high, scale)
    "count_1":        (2,       1,       2,     "int"),
    "cond_mean_1":    (0.00345, 0.00227, 0.727, "log"),
    "pf_next_1":      (0.00024, 2e-07,   0.71,  "log"),
    "importance_1":   (0.99,    0.336,   1.0,   "linear"),
    "p_detect_1":     (0.204,   0.104,   0.904, "linear"),
    "cost_inspect_1": (0,       0,       4,     "int"),
}

def policy(assets, system, t, memory, c):
    importance = assets["importance"]
    cond_mean = assets["cond_mean"]
    pf_next = assets["pf_next"]
    p_detect = assets["p_detect"]
    cost_inspect = assets["cost_inspect"]
    last_outcome = assets["last_outcome"]
    pf = assets["pf"]
    action = np.full(pf.shape, NO_ACTION)
    inspect = top(importance, c["count_1"], (cond_mean > c["cond_mean_1"]) & ((pf_next > c["pf_next_1"]) & ((importance > c["importance_1"]) & (p_detect > c["p_detect_1"]))))
    action = np.where(inspect, INSPECT, action)
    repair = (cost_inspect > c["cost_inspect_1"]) & (last_outcome == 1)
    action = np.where(repair, REPAIR, action)
    return action, pf
