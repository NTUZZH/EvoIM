# setting owf_1, cost 24.0743 (standard error 0.089) on the fresh episodes
PARAMS = {
    # name: (value, low, high, scale)
    "value_1":      (23.2,    10.0,  30.2,  "linear"),
    "steps_left_1": (19,      0,     20,    "int"),
    "pf_next_1":    (0.00209, 2e-07, 0.324, "log"),
    "steps_left_2": (18,      0,     20,    "int"),
    "value_2":      (24.6,    10.0,  30.2,  "linear"),
}

def policy(assets, system, t, memory, c):
    cost_repair = assets["cost_repair"]
    pf_next = assets["pf_next"]
    steps_left = system["steps_left"]
    pf = assets["pf"]
    action = np.full(pf.shape, NO_ACTION)
    inspect = ((cost_repair + pf_next) < c["value_1"]) & (steps_left < c["steps_left_1"])
    action = np.where(inspect, INSPECT, action)
    repair = ((pf_next > c["pf_next_1"]) & (steps_left < c["steps_left_2"])) & ((cost_repair + pf_next) < c["value_2"])
    action = np.where(repair, REPAIR, action)
    return action, pf
