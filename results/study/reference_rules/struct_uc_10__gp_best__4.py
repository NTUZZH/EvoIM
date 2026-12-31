# setting struct_uc_10, cost 51.6385 (standard error 0.16) on the fresh episodes
PARAMS = {
    # name: (value, low, high, scale)
    "cond_mean_1":          (0.908,    0.647,    0.935, "linear"),
    "steps_since_repair_1": (25,       -1,       29,    "int"),
    "importance_1":         (0.329,    6.33e-07, 0.499, "log"),
    "pf_1":                 (0.000847, 1.64e-08, 0.513, "log"),
    "pf_next_1":            (0.0545,   2e-07,    0.532, "log"),
    "period_1":             (29,       1,        30,    "int"),
    "importance_2":         (0.499,    6.33e-07, 0.499, "log"),
    "steps_since_repair_2": (25,       -1,       29,    "int"),
    "cond_mean_2":          (0.647,    0.647,    0.935, "linear"),
}

def policy(assets, system, t, memory, c):
    cond_mean = assets["cond_mean"]
    steps_since_repair = assets["steps_since_repair"]
    importance = assets["importance"]
    pf = assets["pf"]
    pf_next = assets["pf_next"]
    action = np.full(pf.shape, NO_ACTION)
    inspect = ((cond_mean > c["cond_mean_1"]) | (steps_since_repair < c["steps_since_repair_1"])) & ((importance > c["importance_1"]) | (pf > c["pf_1"]))
    action = np.where(inspect, INSPECT, action)
    repair = (pf_next > c["pf_next_1"]) | (((t % c["period_1"] == 0) & ((importance > c["importance_2"]) | (steps_since_repair < c["steps_since_repair_2"]))) & (cond_mean < c["cond_mean_2"]))
    action = np.where(repair, REPAIR, action)
    return action, pf
