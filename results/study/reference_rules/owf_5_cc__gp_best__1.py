# setting owf_5_cc, cost 138.505 (standard error 0.21) on the fresh episodes
PARAMS = {
    # name: (value, low, high, scale)
    "p_detect_1":           (0.31,    0.108, 0.842, "linear"),
    "steps_since_repair_1": (19,      -1,    19,    "int"),
    "count_1":              (5,       1,     10,    "int"),
    "pf_next_1":            (0.00208, 2e-07, 0.663, "log"),
}

def policy(assets, system, t, memory, c):
    level = assets["level"]
    p_detect = assets["p_detect"]
    steps_since_repair = assets["steps_since_repair"]
    cost_repair = assets["cost_repair"]
    pf_next = assets["pf_next"]
    pf = assets["pf"]
    action = np.full(pf.shape, NO_ACTION)
    inspect = level == 0
    action = np.where(inspect, INSPECT, action)
    repair = ((p_detect > c["p_detect_1"]) | (steps_since_repair > c["steps_since_repair_1"])) & top(-cost_repair, c["count_1"], pf_next > c["pf_next_1"])
    action = np.where(repair, REPAIR, action)
    return action, pf
