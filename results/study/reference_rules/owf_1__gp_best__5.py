# setting owf_1, cost 24.6122 (standard error 0.091) on the fresh episodes
PARAMS = {
    # name: (value, low, high, scale)
    "pf_next_1": (0.00208, 2e-07, 0.228, "log"),
}

def policy(assets, system, t, memory, c):
    level = assets["level"]
    pf_next = assets["pf_next"]
    pf = assets["pf"]
    action = np.full(pf.shape, NO_ACTION)
    inspect = level == 0
    action = np.where(inspect, INSPECT, action)
    repair = (pf_next > c["pf_next_1"]) & (level == 0)
    action = np.where(repair, REPAIR, action)
    return action, pf
