# setting owf_5_per_level, cost 258.804 (standard error 0.25) on the fresh episodes
PARAMS = {
    # name: (value, low, high, scale)
    "p_detect_1": (0.206,    0.111, 0.73,  "linear"),
    "pf_next_1":  (0.000233, 2e-07, 0.387, "log"),
}

def policy(assets, system, t, memory, c):
    p_detect = assets["p_detect"]
    pf_next = assets["pf_next"]
    last_outcome = assets["last_outcome"]
    pf = assets["pf"]
    action = np.full(pf.shape, NO_ACTION)
    inspect = (p_detect > c["p_detect_1"]) & (pf_next > c["pf_next_1"])
    action = np.where(inspect, INSPECT, action)
    repair = last_outcome == 1
    action = np.where(repair, REPAIR, action)
    return action, pf
