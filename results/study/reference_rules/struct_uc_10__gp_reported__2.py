# setting struct_uc_10, cost 51.2349 (standard error 0.15) on the fresh episodes
PARAMS = {
    # name: (value, low, high, scale)
    "pf_1":         (0.00104, 1.64e-08, 0.46,  "log"),
    "steps_left_1": (4,       0,        30,    "int"),
    "pf_next_1":    (0.0475,  2e-07,    0.475, "log"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    steps_left = system["steps_left"]
    pf_next = assets["pf_next"]
    last_outcome = assets["last_outcome"]
    action = np.full(pf.shape, NO_ACTION)
    inspect = (pf > c["pf_1"]) & (steps_left > c["steps_left_1"])
    action = np.where(inspect, INSPECT, action)
    repair = (pf_next > c["pf_next_1"]) & (last_outcome == 1)
    action = np.where(repair, REPAIR, action)
    return action, pf
