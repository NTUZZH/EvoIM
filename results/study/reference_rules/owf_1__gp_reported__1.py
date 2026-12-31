# setting owf_1, cost 24.0811 (standard error 0.089) on the fresh episodes
PARAMS = {
    # name: (value, low, high, scale)
    "value_1":      (25.7,    10.0,  30.2,  "linear"),
    "steps_left_1": (19,      0,     20,    "int"),
    "pf_next_1":    (0.00198, 2e-07, 0.324, "log"),
}

def policy(assets, system, t, memory, c):
    cost_repair = assets["cost_repair"]
    pf_next = assets["pf_next"]
    steps_left = system["steps_left"]
    last_outcome = assets["last_outcome"]
    pf = assets["pf"]
    action = np.full(pf.shape, NO_ACTION)
    inspect = ((cost_repair + pf_next) < c["value_1"]) & (steps_left < c["steps_left_1"])
    action = np.where(inspect, INSPECT, action)
    repair = (pf_next > c["pf_next_1"]) & (last_outcome == 1)
    action = np.where(repair, REPAIR, action)
    return action, pf
