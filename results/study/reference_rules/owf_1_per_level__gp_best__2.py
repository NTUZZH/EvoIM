# setting owf_1_per_level, cost 51.9521 (standard error 0.12) on the fresh episodes
PARAMS = {
    # name: (value, low, high, scale)
    "p_detect_1": (0.204,    0.119,    0.787, "linear"),
    "value_1":    (3.38e-06, 8.02e-09, 0.385, "log"),
    "value_2":    (0.399,    0.119,    0.48,  "linear"),
    "p_detect_2": (0.346,    0.119,    0.787, "linear"),
    "p_detect_3": (0.358,    0.119,    0.787, "linear"),
}

def policy(assets, system, t, memory, c):
    p_detect = assets["p_detect"]
    pf = assets["pf"]
    steps_since_inspection = assets["steps_since_inspection"]
    last_outcome = assets["last_outcome"]
    action = np.full(pf.shape, NO_ACTION)
    inspect = (p_detect > c["p_detect_1"]) & (((pf / (1 + np.abs(steps_since_inspection))) > c["value_1"]) & ((p_detect - pf) < c["value_2"]))
    action = np.where(inspect, INSPECT, action)
    repair = ((p_detect > c["p_detect_2"]) & ((p_detect > c["p_detect_3"]) & (last_outcome == 1))) & (last_outcome == 1)
    action = np.where(repair, REPAIR, action)
    return action, pf
