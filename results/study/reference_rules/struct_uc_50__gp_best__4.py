# setting struct_uc_50, cost 201.045 (standard error 0.3) on the fresh episodes
PARAMS = {
    # name: (value, low, high, scale)
    "count_1":   (19,       1,        50,     "int"),
    "value_1":   (0.000205, 1.39e-07, 0.0355, "log"),
    "pf_next_1": (0.0575,   2e-07,    0.774,  "log"),
}

def policy(assets, system, t, memory, c):
    pf_next = assets["pf_next"]
    steps_since_repair = assets["steps_since_repair"]
    last_outcome = assets["last_outcome"]
    pf = assets["pf"]
    action = np.full(pf.shape, NO_ACTION)
    inspect = top(pf_next, c["count_1"], (pf_next / (1 + np.abs(steps_since_repair))) > c["value_1"])
    action = np.where(inspect, INSPECT, action)
    repair = (pf_next > c["pf_next_1"]) & (last_outcome == 1)
    action = np.where(repair, REPAIR, action)
    return action, pf
