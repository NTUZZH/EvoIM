# setting struct_uc_10, cost 51.271 (standard error 0.15) on the fresh episodes
PARAMS = {
    # name: (value, low, high, scale)
    "pf_1":         (0.000848, 1.64e-08, 0.589, "log"),
    "steps_left_1": (5,        0,        30,    "int"),
    "pf_2":         (0.0204,   1.64e-08, 0.589, "log"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    steps_left = system["steps_left"]
    action = np.full(pf.shape, NO_ACTION)
    inspect = (pf > c["pf_1"]) & (steps_left > c["steps_left_1"])
    action = np.where(inspect, INSPECT, action)
    repair = pf > c["pf_2"]
    action = np.where(repair, REPAIR, action)
    return action, pf
