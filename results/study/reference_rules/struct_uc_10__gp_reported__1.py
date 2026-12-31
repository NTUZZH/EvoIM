# setting struct_uc_10, cost 52.0924 (standard error 0.16) on the fresh episodes
PARAMS = {
    # name: (value, low, high, scale)
    "pf_1":                 (0.00169, 1.64e-08, 0.66,  "log"),
    "steps_since_repair_1": (25,      -1,       29,    "int"),
    "p_detect_1":           (0.4,     0.0736,   0.805, "linear"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    steps_since_repair = assets["steps_since_repair"]
    p_detect = assets["p_detect"]
    importance = assets["importance"]
    action = np.full(pf.shape, NO_ACTION)
    inspect = (pf > c["pf_1"]) & (steps_since_repair < c["steps_since_repair_1"])
    action = np.where(inspect, INSPECT, action)
    repair = (p_detect > c["p_detect_1"]) & (p_detect > importance)
    action = np.where(repair, REPAIR, action)
    return action, pf
