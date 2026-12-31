# setting owf_5_per_level, cost 256.775 (standard error 0.25) on the fresh episodes
PARAMS = {
    # name: (value, low, high, scale)
    "p_detect_1": (0.205,    0.101, 0.796, "linear"),
    "pf_next_1":  (0.000215, 2e-07, 0.562, "log"),
    "value_1":    (0.33,     0.101, 1.43,  "linear"),
}

def policy(assets, system, t, memory, c):
    p_detect = assets["p_detect"]
    pf_next = assets["pf_next"]
    cond_mean = assets["cond_mean"]
    cost_inspect = assets["cost_inspect"]
    pf = assets["pf"]
    action = np.full(pf.shape, NO_ACTION)
    inspect = (p_detect > c["p_detect_1"]) & (pf_next > c["pf_next_1"])
    action = np.where(inspect, INSPECT, action)
    repair = np.maximum(cond_mean, np.maximum(p_detect, (cost_inspect * pf))) > c["value_1"]
    action = np.where(repair, REPAIR, action)
    return action, pf
