# setting owf_5_per_level, cost 261.788 (standard error 0.25) on the fresh episodes
PARAMS = {
    # name: (value, low, high, scale)
    "pf_1":         (1.88e-06, 8.02e-09, 0.535, "log"),
    "p_detect_1":   (0.204,    0.111,    0.788, "linear"),
    "count_1":      (8,        1,        10,    "int"),
    "p_detect_2":   (0.122,    0.111,    0.788, "linear"),
    "pf_2":         (3.52e-05, 8.02e-09, 0.535, "log"),
    "p_detect_3":   (0.308,    0.111,    0.788, "linear"),
    "importance_1": (0.765,    0.455,    1.0,   "linear"),
    "count_2":      (6,        1,        10,    "int"),
    "p_detect_4":   (0.149,    0.111,    0.788, "linear"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    p_detect = assets["p_detect"]
    importance = assets["importance"]
    pf_next = assets["pf_next"]
    action = np.full(pf.shape, NO_ACTION)
    inspect = (pf > c["pf_1"]) & ((p_detect > c["p_detect_1"]) & top(pf, c["count_1"], p_detect > c["p_detect_2"]))
    action = np.where(inspect, INSPECT, action)
    repair = (pf > c["pf_2"]) & ((p_detect > c["p_detect_3"]) & ((importance > c["importance_1"]) & top(pf_next, c["count_2"], p_detect > c["p_detect_4"])))
    action = np.where(repair, REPAIR, action)
    return action, pf
