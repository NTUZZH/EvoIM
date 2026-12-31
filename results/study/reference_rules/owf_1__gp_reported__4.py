# setting owf_1, cost 24.3304 (standard error 0.093) on the fresh episodes
PARAMS = {
    # name: (value, low, high, scale)
    "cost_inspect_1": (4,        0,        4,     "int"),
    "steps_left_1":   (19,       0,        20,    "int"),
    "cost_inspect_2": (3,        0,        4,     "int"),
    "count_1":        (2,        1,        2,     "int"),
    "pf_1":           (0.000508, 8.02e-09, 0.275, "log"),
}

def policy(assets, system, t, memory, c):
    cost_inspect = assets["cost_inspect"]
    steps_left = system["steps_left"]
    pf_next = assets["pf_next"]
    pf = assets["pf"]
    action = np.full(pf.shape, NO_ACTION)
    inspect = (cost_inspect < c["cost_inspect_1"]) & (steps_left < c["steps_left_1"])
    action = np.where(inspect, INSPECT, action)
    repair = (cost_inspect < c["cost_inspect_2"]) & top(pf_next * pf_next, c["count_1"], pf > c["pf_1"])
    action = np.where(repair, REPAIR, action)
    return action, pf
