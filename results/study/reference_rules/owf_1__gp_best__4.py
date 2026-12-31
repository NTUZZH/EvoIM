# setting owf_1, cost 24.076 (standard error 0.089) on the fresh episodes
PARAMS = {
    # name: (value, low, high, scale)
    "cost_inspect_1": (3,       0,     4,     "int"),
    "steps_left_1":   (19,      0,     20,    "int"),
    "count_1":        (1,       1,     2,     "int"),
    "steps_left_2":   (18,      0,     20,    "int"),
    "count_2":        (2,       1,     2,     "int"),
    "pf_next_1":      (0.00207, 2e-07, 0.341, "log"),
}

def policy(assets, system, t, memory, c):
    cost_inspect = assets["cost_inspect"]
    steps_left = system["steps_left"]
    pf_next = assets["pf_next"]
    pf = assets["pf"]
    level = assets["level"]
    action = np.full(pf.shape, NO_ACTION)
    inspect = (cost_inspect < c["cost_inspect_1"]) & (steps_left < c["steps_left_1"])
    action = np.where(inspect, INSPECT, action)
    repair = top(pf_next, c["count_1"], ((steps_left < c["steps_left_2"]) & top(pf, c["count_2"], pf_next > c["pf_next_1"])) & (level == 0))
    action = np.where(repair, REPAIR, action)
    return action, pf
