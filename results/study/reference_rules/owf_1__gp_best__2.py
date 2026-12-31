# setting owf_1, cost 24.4917 (standard error 0.089) on the fresh episodes
PARAMS = {
    # name: (value, low, high, scale)
    "pf_next_1":    (0.00349, 2e-07, 0.503, "log"),
    "pf_next_2":    (0.00188, 2e-07, 0.503, "log"),
    "steps_left_1": (1,       0,     20,    "int"),
}

def policy(assets, system, t, memory, c):
    pf_next = assets["pf_next"]
    level = assets["level"]
    steps_left = system["steps_left"]
    pf = assets["pf"]
    action = np.full(pf.shape, NO_ACTION)
    inspect = (pf_next < c["pf_next_1"]) & (level == 0)
    action = np.where(inspect, INSPECT, action)
    repair = (pf_next > c["pf_next_2"]) & ((steps_left > c["steps_left_1"]) & (level == 0))
    action = np.where(repair, REPAIR, action)
    return action, pf
