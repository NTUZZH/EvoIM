# setting struct_c_10, cost 45.3958 (standard error 0.39) on the fresh episodes
PARAMS = {
    # name: (value, low, high, scale)
    "pf_1":      (0.00147, 6.41e-09, 0.641, "log"),
    "count_1":   (9,       1,        10,    "int"),
    "pf_next_1": (0.0325,  6.6e-09,  0.66,  "log"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    pf_next = assets["pf_next"]
    action = np.full(pf.shape, NO_ACTION)
    inspect = (pf > c["pf_1"]) & top(pf, c["count_1"])
    action = np.where(inspect, INSPECT, action)
    repair = pf_next > c["pf_next_1"]
    action = np.where(repair, REPAIR, action)
    return action, pf
