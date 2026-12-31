# setting struct_uc_10, cost 51.6465 (standard error 0.16) on the fresh episodes
PARAMS = {
    # name: (value, low, high, scale)
    "pf_1":                 (0.000945, 1.64e-08, 0.513, "log"),
    "cond_mean_1":          (0.862,    0.647,    0.935, "linear"),
    "steps_since_repair_1": (25,       -1,       29,    "int"),
    "pf_2":                 (0.464,    1.64e-08, 0.513, "log"),
    "pf_next_1":            (0.0362,   2e-07,    0.532, "log"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    cond_mean = assets["cond_mean"]
    steps_since_repair = assets["steps_since_repair"]
    pf_next = assets["pf_next"]
    action = np.full(pf.shape, NO_ACTION)
    inspect = (pf > c["pf_1"]) & ((cond_mean > c["cond_mean_1"]) | (steps_since_repair < c["steps_since_repair_1"]))
    action = np.where(inspect, INSPECT, action)
    repair = (pf > c["pf_2"]) | (pf_next > c["pf_next_1"])
    action = np.where(repair, REPAIR, action)
    return action, pf
