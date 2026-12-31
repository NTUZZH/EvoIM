# setting struct_c_10, cost 43.5867 (standard error 0.36) on the fresh episodes
PARAMS = {
    # name: (value, low, high, scale)
    "pf_next_1":       (0.00214, 6.6e-09,  0.66,  "log"),
    "common_factor_1": (0.422,   0.266,    0.921, "linear"),
    "value_1":         (0.00801, 1.16e-08, 0.51,  "log"),
}

def policy(assets, system, t, memory, c):
    pf_next = assets["pf_next"]
    common_factor = system["common_factor"]
    p_detect = assets["p_detect"]
    cond_mean = assets["cond_mean"]
    steps_since_repair = assets["steps_since_repair"]
    pf = assets["pf"]
    action = np.full(pf.shape, NO_ACTION)
    inspect = (pf_next > c["pf_next_1"]) & (common_factor > c["common_factor_1"])
    action = np.where(inspect, INSPECT, action)
    repair = (p_detect * (pf_next * np.minimum(cond_mean, steps_since_repair))) > c["value_1"]
    action = np.where(repair, REPAIR, action)
    return action, pf
