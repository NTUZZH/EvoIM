# setting struct_c_10, cost 43.6811 (standard error 0.36) on the fresh episodes
PARAMS = {
    # name: (value, low, high, scale)
    "common_factor_1": (0.427,   0.266,    0.921, "linear"),
    "pf_1":            (0.00143, 6.41e-09, 0.641, "log"),
    "common_factor_2": (0.4,     0.266,    0.921, "linear"),
    "steps_left_1":    (0,       0,        30,    "int"),
    "value_1":         (0.00799, 1.16e-08, 0.51,  "log"),
}

def policy(assets, system, t, memory, c):
    common_factor = system["common_factor"]
    pf = assets["pf"]
    steps_left = system["steps_left"]
    p_detect = assets["p_detect"]
    pf_next = assets["pf_next"]
    cond_mean = assets["cond_mean"]
    steps_since_repair = assets["steps_since_repair"]
    action = np.full(pf.shape, NO_ACTION)
    inspect = (common_factor > c["common_factor_1"]) & ((pf > c["pf_1"]) & ((common_factor > c["common_factor_2"]) | (steps_left < c["steps_left_1"])))
    action = np.where(inspect, INSPECT, action)
    repair = (p_detect * (pf_next * np.minimum(cond_mean, steps_since_repair))) > c["value_1"]
    action = np.where(repair, REPAIR, action)
    return action, pf
