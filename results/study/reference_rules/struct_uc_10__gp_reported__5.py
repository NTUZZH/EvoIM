# setting struct_uc_10, cost 52.5848 (standard error 0.16) on the fresh episodes
PARAMS = {
    # name: (value, low, high, scale)
    "p_detect_1": (0.12,    0.0739, 0.696, "linear"),
    "pf_next_1":  (0.00217, 2e-07,  0.468, "log"),
    "p_detect_2": (0.428,   0.0739, 0.696, "linear"),
}

def policy(assets, system, t, memory, c):
    p_detect = assets["p_detect"]
    pf_next = assets["pf_next"]
    pf = assets["pf"]
    action = np.full(pf.shape, NO_ACTION)
    inspect = (p_detect > c["p_detect_1"]) & (pf_next > c["pf_next_1"])
    action = np.where(inspect, INSPECT, action)
    repair = p_detect > c["p_detect_2"]
    action = np.where(repair, REPAIR, action)
    return action, pf
