# setting struct_uc_50, cost 200.56 (standard error 0.33) on the fresh episodes
PARAMS = {
    # name: (value, low, high, scale)
    "pf_next_1":            (0.000855, 2e-07, 0.752, "log"),
    "pf_next_2":            (0.0033,   2e-07, 0.752, "log"),
    "steps_since_repair_1": (25,       -1,    29,    "int"),
    "cond_mean_1":          (0.861,    0.65,  0.972, "linear"),
}

def policy(assets, system, t, memory, c):
    pf_next = assets["pf_next"]
    steps_since_repair = assets["steps_since_repair"]
    cond_mean = assets["cond_mean"]
    pf = assets["pf"]
    action = np.full(pf.shape, NO_ACTION)
    inspect = (pf_next > c["pf_next_1"]) & ((pf_next > c["pf_next_2"]) & (steps_since_repair < c["steps_since_repair_1"]))
    action = np.where(inspect, INSPECT, action)
    repair = cond_mean > c["cond_mean_1"]
    action = np.where(repair, REPAIR, action)
    return action, pf
