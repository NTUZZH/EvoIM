# setting owf_5_per_level, cost 256.439 (standard error 0.25) on the fresh episodes
PARAMS = {
    # name: (value, low, high, scale)
    "cost_inspect_1": (0,        0,     4,     "int"),
    "p_detect_1":     (0.205,    0.101, 0.796, "linear"),
    "pf_next_1":      (0.000189, 2e-07, 0.562, "log"),
    "p_detect_2":     (0.328,    0.101, 0.796, "linear"),
    "steps_left_1":   (1,        0,     20,    "int"),
}

def policy(assets, system, t, memory, c):
    cost_inspect = assets["cost_inspect"]
    p_detect = assets["p_detect"]
    pf_next = assets["pf_next"]
    steps_left = system["steps_left"]
    pf = assets["pf"]
    action = np.full(pf.shape, NO_ACTION)
    inspect = (cost_inspect > c["cost_inspect_1"]) & ((p_detect > c["p_detect_1"]) & (pf_next > c["pf_next_1"]))
    action = np.where(inspect, INSPECT, action)
    repair = (p_detect > c["p_detect_2"]) & (steps_left > c["steps_left_1"])
    action = np.where(repair, REPAIR, action)
    return action, pf
