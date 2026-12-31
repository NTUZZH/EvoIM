# setting owf_1_per_level, cost 50.5996 (standard error 0.097) on the fresh episodes
PARAMS = {
    # name: (value, low, high, scale)
    "pf_next_1":    (0.000133, 2e-07,    0.339, "log"),
    "p_detect_1":   (0.204,    0.106,    0.705, "linear"),
    "pf_sys_1":     (7.43e-05, 8.02e-09, 0.325, "log"),
    "pf_next_2":    (8.73e-07, 2e-07,    0.339, "log"),
    "steps_left_1": (4,        0,        20,    "int"),
    "pf_1":         (0.217,    8.02e-09, 0.311, "log"),
}

def policy(assets, system, t, memory, c):
    pf_next = assets["pf_next"]
    p_detect = assets["p_detect"]
    pf_sys = system["pf_sys"]
    steps_left = system["steps_left"]
    last_outcome = assets["last_outcome"]
    pf = assets["pf"]
    action = np.full(pf.shape, NO_ACTION)
    inspect = (pf_next > c["pf_next_1"]) & (((p_detect > c["p_detect_1"]) & (pf_sys > c["pf_sys_1"])) & ((pf_next > c["pf_next_2"]) & (steps_left > c["steps_left_1"])))
    action = np.where(inspect, INSPECT, action)
    repair = (last_outcome == 1) & np.logical_not(pf > c["pf_1"])
    action = np.where(repair, REPAIR, action)
    return action, pf
