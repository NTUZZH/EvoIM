# setting struct_uc_50, cost 204.083 (standard error 0.33) on the fresh episodes
PARAMS = {
    # name: (value, low, high, scale)
    "p_detect_1": (0.118,    0.0678,   0.85,  "linear"),
    "value_1":    (1.15e-05, 5.73e-09, 0.573, "log"),
    "value_2":    (1.17,     1.34e-06, 21.9,  "log"),
}

def policy(assets, system, t, memory, c):
    p_detect = assets["p_detect"]
    pf_next = assets["pf_next"]
    steps_since_repair = assets["steps_since_repair"]
    last_outcome = assets["last_outcome"]
    pf = assets["pf"]
    action = np.full(pf.shape, NO_ACTION)
    inspect = (p_detect > c["p_detect_1"]) & ((pf_next * pf_next) > c["value_1"])
    action = np.where(inspect, INSPECT, action)
    repair = ((pf_next * steps_since_repair) > c["value_2"]) & (last_outcome == 1)
    action = np.where(repair, REPAIR, action)
    return action, pf
