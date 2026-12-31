# setting struct_uc_50, cost 198.306 (standard error 0.3) on the fresh episodes
PARAMS = {
    # name: (value, low, high, scale)
    "pf_next_1":            (0.00286, 2e-07, 0.752, "log"),
    "steps_since_repair_1": (25,      -1,    29,    "int"),
    "count_1":              (38,      1,     50,    "int"),
    "cond_mean_1":          (0.784,   0.65,  0.972, "linear"),
    "pf_next_2":            (0.0489,  2e-07, 0.752, "log"),
    "steps_since_repair_2": (28,      -1,    29,    "int"),
}

def policy(assets, system, t, memory, c):
    pf_next = assets["pf_next"]
    steps_since_repair = assets["steps_since_repair"]
    pf = assets["pf"]
    cond_mean = assets["cond_mean"]
    action = np.full(pf.shape, NO_ACTION)
    inspect = ((pf_next > c["pf_next_1"]) & (steps_since_repair < c["steps_since_repair_1"])) & top(pf, c["count_1"])
    action = np.where(inspect, INSPECT, action)
    repair = (cond_mean > c["cond_mean_1"]) & ((pf_next > c["pf_next_2"]) & (steps_since_repair < c["steps_since_repair_2"]))
    action = np.where(repair, REPAIR, action)
    return action, pf
