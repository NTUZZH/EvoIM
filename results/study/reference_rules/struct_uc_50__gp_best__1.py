# setting struct_uc_50, cost 199.253 (standard error 0.32) on the fresh episodes
PARAMS = {
    # name: (value, low, high, scale)
    "importance_1": (0.000113, 3.13e-09, 0.313, "log"),
    "steps_left_1": (4,        0,        30,    "int"),
    "p_detect_1":   (0.313,    0.0649,   0.878, "linear"),
    "pf_1":         (0.00211,  1.64e-08, 0.789, "log"),
    "pf_2":         (0.0466,   1.64e-08, 0.789, "log"),
}

def policy(assets, system, t, memory, c):
    importance = assets["importance"]
    steps_left = system["steps_left"]
    p_detect = assets["p_detect"]
    pf = assets["pf"]
    action = np.full(pf.shape, NO_ACTION)
    inspect = ((importance > c["importance_1"]) & (steps_left > c["steps_left_1"])) & ((p_detect > c["p_detect_1"]) | (pf > c["pf_1"]))
    action = np.where(inspect, INSPECT, action)
    repair = pf > c["pf_2"]
    action = np.where(repair, REPAIR, action)
    return action, pf
