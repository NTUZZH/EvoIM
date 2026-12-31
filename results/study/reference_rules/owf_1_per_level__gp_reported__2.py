# setting owf_1_per_level, cost 52.1043 (standard error 0.12) on the fresh episodes
PARAMS = {
    # name: (value, low, high, scale)
    "p_detect_1":   (0.203,    0.119,    0.787, "linear"),
    "value_1":      (8.61e-07, 8.02e-09, 0.385, "log"),
    "importance_1": (1.0,      0.469,    1.0,   "linear"),
    "p_detect_2":   (0.343,    0.119,    0.787, "linear"),
}

def policy(assets, system, t, memory, c):
    p_detect = assets["p_detect"]
    pf = assets["pf"]
    steps_since_inspection = assets["steps_since_inspection"]
    importance = assets["importance"]
    action = np.full(pf.shape, NO_ACTION)
    inspect = (p_detect > c["p_detect_1"]) & (((pf / (1 + np.abs(steps_since_inspection))) > c["value_1"]) & (importance < c["importance_1"]))
    action = np.where(inspect, INSPECT, action)
    repair = p_detect > c["p_detect_2"]
    action = np.where(repair, REPAIR, action)
    return action, pf
