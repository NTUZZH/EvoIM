# setting owf_5_per_level, cost 251.646 (standard error 0.22) on the fresh episodes
PARAMS = {
    # name: (value, low, high, scale)
    "pf_1":         (2.47e-05, 8.02e-09, 0.755, "log"),
    "p_detect_1":   (0.204,    0.109,    0.92,  "linear"),
    "steps_left_1": (4,        0,        20,    "int"),
    "pf_2":         (0.000643, 8.02e-09, 0.755, "log"),
    "p_detect_2":   (0.32,     0.109,    0.92,  "linear"),
    "pf_3":         (2.71e-07, 8.02e-09, 0.755, "log"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    p_detect = assets["p_detect"]
    steps_left = system["steps_left"]
    action = np.full(pf.shape, NO_ACTION)
    inspect = (pf > c["pf_1"]) & ((p_detect > c["p_detect_1"]) & (steps_left > c["steps_left_1"]))
    action = np.where(inspect, INSPECT, action)
    repair = (pf > c["pf_2"]) & ((p_detect > c["p_detect_2"]) & (pf > c["pf_3"]))
    action = np.where(repair, REPAIR, action)
    return action, pf
