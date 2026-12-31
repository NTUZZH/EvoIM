# setting owf_1, cost 24.6207 (standard error 0.091) on the fresh episodes
PARAMS = {
    # name: (value, low, high, scale)
    "p_detect_1":    (0.354,   0.134, 0.687, "linear"),
    "pf_next_1":     (0.00197, 2e-07, 0.386, "log"),
    "p_detect_2":    (0.152,   0.134, 0.687, "linear"),
    "cost_repair_1": (19,      9,     30,    "int"),
}

def policy(assets, system, t, memory, c):
    p_detect = assets["p_detect"]
    level = assets["level"]
    pf_next = assets["pf_next"]
    cost_repair = assets["cost_repair"]
    pf = assets["pf"]
    action = np.full(pf.shape, NO_ACTION)
    inspect = (p_detect > c["p_detect_1"]) | np.logical_not(level == 1)
    action = np.where(inspect, INSPECT, action)
    repair = (pf_next > c["pf_next_1"]) & ((p_detect > c["p_detect_2"]) & np.logical_not(cost_repair > c["cost_repair_1"]))
    action = np.where(repair, REPAIR, action)
    return action, pf
