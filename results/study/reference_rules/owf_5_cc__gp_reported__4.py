# setting owf_5_cc, cost 134.661 (standard error 0.21) on the fresh episodes
PARAMS = {
    # name: (value, low, high, scale)
    "steps_left_1": (19,      0,     20,    "int"),
    "pf_next_1":    (0.00209, 2e-07, 0.662, "log"),
}

def policy(assets, system, t, memory, c):
    steps_left = system["steps_left"]
    level = assets["level"]
    pf_next = assets["pf_next"]
    last_outcome = assets["last_outcome"]
    pf = assets["pf"]
    action = np.full(pf.shape, NO_ACTION)
    inspect = (steps_left < c["steps_left_1"]) & (level == 0)
    action = np.where(inspect, INSPECT, action)
    repair = (pf_next > c["pf_next_1"]) & (last_outcome == 1)
    action = np.where(repair, REPAIR, action)
    return action, pf
