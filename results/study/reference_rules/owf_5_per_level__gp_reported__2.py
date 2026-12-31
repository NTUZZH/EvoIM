# setting owf_5_per_level, cost 251.808 (standard error 0.23) on the fresh episodes
PARAMS = {
    # name: (value, low, high, scale)
    "pf_1":         (2.22e-05, 8.02e-09, 0.755, "log"),
    "p_detect_1":   (0.205,    0.109,    0.92,  "linear"),
    "steps_left_1": (4,        0,        20,    "int"),
    "p_detect_2":   (0.329,    0.109,    0.92,  "linear"),
    "pf_2":         (1.11e-06, 8.02e-09, 0.755, "log"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    p_detect = assets["p_detect"]
    steps_left = system["steps_left"]
    action = np.full(pf.shape, NO_ACTION)
    inspect = (pf > c["pf_1"]) & ((p_detect > c["p_detect_1"]) & (steps_left > c["steps_left_1"]))
    action = np.where(inspect, INSPECT, action)
    repair = (p_detect > c["p_detect_2"]) & (pf > c["pf_2"])
    action = np.where(repair, REPAIR, action)
    return action, pf
