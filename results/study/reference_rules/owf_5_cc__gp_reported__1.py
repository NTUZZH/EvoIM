# setting owf_5_cc, cost 138.504 (standard error 0.21) on the fresh episodes
PARAMS = {
    # name: (value, low, high, scale)
    "steps_since_inspection_1": (19,      -1,    19,    "int"),
    "count_1":                  (10,      1,     10,    "int"),
    "pf_next_1":                (0.00209, 2e-07, 0.663, "log"),
}

def policy(assets, system, t, memory, c):
    level = assets["level"]
    steps_since_inspection = assets["steps_since_inspection"]
    steps_since_repair = assets["steps_since_repair"]
    pf_next = assets["pf_next"]
    pf = assets["pf"]
    action = np.full(pf.shape, NO_ACTION)
    inspect = level == 0
    action = np.where(inspect, INSPECT, action)
    repair = ((steps_since_inspection > c["steps_since_inspection_1"]) | (level == 0)) & top(steps_since_repair, c["count_1"], pf_next > c["pf_next_1"])
    action = np.where(repair, REPAIR, action)
    return action, pf
