# setting owf_1_per_level, cost 53.5132 (standard error 0.12) on the fresh episodes
PARAMS = {
    # name: (value, low, high, scale)
    "value_1":     (0.165,  0.105,   0.312, "linear"),
    "cond_mean_1": (0.0189, 0.00293, 0.383, "log"),
}

def policy(assets, system, t, memory, c):
    p_detect = assets["p_detect"]
    cond_mean = assets["cond_mean"]
    last_outcome = assets["last_outcome"]
    pf = assets["pf"]
    action = np.full(pf.shape, NO_ACTION)
    inspect = ((p_detect / (1 + np.abs(p_detect))) / (1 + np.abs(cond_mean))) > c["value_1"]
    action = np.where(inspect, INSPECT, action)
    repair = (cond_mean > c["cond_mean_1"]) & (last_outcome == 1)
    action = np.where(repair, REPAIR, action)
    return action, pf
