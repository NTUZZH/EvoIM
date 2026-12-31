# setting owf_5_per_level, cost 251.646 (standard error 0.22) on the fresh episodes
PARAMS = {
    # name: (value, low, high, scale)
    "steps_left_1": (4,        0,     20,    "int"),
    "p_detect_1":   (0.204,    0.109, 0.795, "linear"),
    "pf_next_1":    (0.000159, 2e-07, 0.537, "log"),
    "p_detect_2":   (0.32,     0.109, 0.795, "linear"),
}

def policy(assets, system, t, memory, c):
    steps_left = system["steps_left"]
    p_detect = assets["p_detect"]
    pf_next = assets["pf_next"]
    pf = assets["pf"]
    action = np.full(pf.shape, NO_ACTION)
    inspect = (steps_left > c["steps_left_1"]) & ((p_detect > c["p_detect_1"]) & (pf_next > c["pf_next_1"]))
    action = np.where(inspect, INSPECT, action)
    repair = p_detect > c["p_detect_2"]
    action = np.where(repair, REPAIR, action)
    return action, pf
