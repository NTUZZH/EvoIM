# setting struct_uc_10, cost 51.2013 (standard error 0.15) on the fresh episodes
PARAMS = {
    # name: (value, low, high, scale)
    "steps_left_1":         (5,        0,        30,    "int"),
    "steps_since_repair_1": (-1,       -1,       29,    "int"),
    "pf_1":                 (0.00087,  1.64e-08, 0.589, "log"),
    "pf_2":                 (1.67e-06, 1.64e-08, 0.589, "log"),
    "steps_left_2":         (2,        0,        30,    "int"),
    "steps_since_repair_2": (29,       -1,       29,    "int"),
    "pf_3":                 (0.0279,   1.64e-08, 0.589, "log"),
    "steps_since_repair_3": (28,       -1,       29,    "int"),
}

def policy(assets, system, t, memory, c):
    steps_left = system["steps_left"]
    steps_since_repair = assets["steps_since_repair"]
    pf = assets["pf"]
    action = np.full(pf.shape, NO_ACTION)
    inspect = (steps_left > c["steps_left_1"]) & ((steps_since_repair > c["steps_since_repair_1"]) & ((pf > c["pf_1"]) & ((pf > c["pf_2"]) & (steps_left > c["steps_left_2"]))))
    action = np.where(inspect, INSPECT, action)
    repair = (steps_since_repair > c["steps_since_repair_2"]) | ((pf > c["pf_3"]) & (steps_since_repair < c["steps_since_repair_3"]))
    action = np.where(repair, REPAIR, action)
    return action, pf
