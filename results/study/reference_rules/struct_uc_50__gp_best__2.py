# setting struct_uc_50, cost 200.806 (standard error 0.32) on the fresh episodes
PARAMS = {
    # name: (value, low, high, scale)
    "pf_1":                 (0.00225, 1.64e-08, 0.842, "log"),
    "steps_since_repair_1": (4,       -1,       29,    "int"),
    "steps_since_repair_2": (26,      -1,       29,    "int"),
    "cond_mean_1":          (0.687,   0.644,    0.989, "linear"),
    "pf_next_1":            (0.082,   2e-07,    0.864, "log"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    steps_since_repair = assets["steps_since_repair"]
    cond_mean = assets["cond_mean"]
    pf_next = assets["pf_next"]
    action = np.full(pf.shape, NO_ACTION)
    inspect = ((pf > c["pf_1"]) & (steps_since_repair > c["steps_since_repair_1"])) & (steps_since_repair < c["steps_since_repair_2"])
    action = np.where(inspect, INSPECT, action)
    repair = (cond_mean > c["cond_mean_1"]) & (pf_next > c["pf_next_1"])
    action = np.where(repair, REPAIR, action)
    return action, pf
