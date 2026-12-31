# setting struct_uc_10, cost 51.6014 (standard error 0.15) on the fresh episodes
PARAMS = {
    # name: (value, low, high, scale)
    "pf_1":                 (0.000881, 1.64e-08, 0.66,  "log"),
    "steps_since_repair_1": (25,       -1,       29,    "int"),
    "count_1":              (8,        1,        10,    "int"),
    "pf_2":                 (0.00653,  1.64e-08, 0.66,  "log"),
    "p_detect_1":           (0.433,    0.0736,   0.805, "linear"),
    "count_2":              (1,        1,        10,    "int"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    steps_since_repair = assets["steps_since_repair"]
    p_detect = assets["p_detect"]
    importance = assets["importance"]
    action = np.full(pf.shape, NO_ACTION)
    inspect = ((pf > c["pf_1"]) & (steps_since_repair < c["steps_since_repair_1"])) & top(pf, c["count_1"])
    action = np.where(inspect, INSPECT, action)
    repair = (pf > c["pf_2"]) & ((p_detect > c["p_detect_1"]) | top(importance, c["count_2"]))
    action = np.where(repair, REPAIR, action)
    return action, pf
