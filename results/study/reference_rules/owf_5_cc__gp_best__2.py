# setting owf_5_cc, cost 134.417 (standard error 0.21) on the fresh episodes
PARAMS = {
    # name: (value, low, high, scale)
    "importance_1":  (1.0,     0.405, 1.0,   "linear"),
    "pf_next_1":     (0.00208, 2e-07, 0.634, "log"),
    "importance_2":  (0.933,   0.405, 1.0,   "linear"),
    "cost_repair_1": (9,       9,     30,    "int"),
}

def policy(assets, system, t, memory, c):
    importance = assets["importance"]
    last_outcome = assets["last_outcome"]
    level = assets["level"]
    pf_next = assets["pf_next"]
    cost_repair = assets["cost_repair"]
    pf = assets["pf"]
    action = np.full(pf.shape, NO_ACTION)
    inspect = (importance < c["importance_1"]) & ((last_outcome == 1) | (level == 0))
    action = np.where(inspect, INSPECT, action)
    repair = (pf_next > c["pf_next_1"]) & ((importance > c["importance_2"]) & ((cost_repair < c["cost_repair_1"]) | (level == 0)))
    action = np.where(repair, REPAIR, action)
    return action, pf
