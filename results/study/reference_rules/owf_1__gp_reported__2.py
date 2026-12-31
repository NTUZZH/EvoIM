# setting owf_1, cost 24.6097 (standard error 0.09) on the fresh episodes
PARAMS = {
    # name: (value, low, high, scale)
    "pf_next_1": (0.00192, 2e-07, 0.503, "log"),
}

def policy(assets, system, t, memory, c):
    level = assets["level"]
    pf_next = assets["pf_next"]
    last_outcome = assets["last_outcome"]
    pf = assets["pf"]
    action = np.full(pf.shape, NO_ACTION)
    inspect = level == 0
    action = np.where(inspect, INSPECT, action)
    repair = (pf_next > c["pf_next_1"]) & (last_outcome == 1)
    action = np.where(repair, REPAIR, action)
    return action, pf
