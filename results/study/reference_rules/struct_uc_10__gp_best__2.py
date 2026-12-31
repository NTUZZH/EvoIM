# setting struct_uc_10, cost 51.1353 (standard error 0.15) on the fresh episodes
PARAMS = {
    # name: (value, low, high, scale)
    "count_1":                  (8,        1,        10,    "int"),
    "pf_1":                     (0.00104,  1.64e-08, 0.46,  "log"),
    "steps_left_1":             (4,        0,        30,    "int"),
    "pf_next_1":                (6.91e-07, 2e-07,    0.475, "log"),
    "pf_next_2":                (0.0334,   2e-07,    0.475, "log"),
    "steps_since_inspection_1": (18,       -1,       29,    "int"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    steps_left = system["steps_left"]
    pf_next = assets["pf_next"]
    steps_since_inspection = assets["steps_since_inspection"]
    last_outcome = assets["last_outcome"]
    action = np.full(pf.shape, NO_ACTION)
    inspect = top(pf - pf, c["count_1"], (pf > c["pf_1"]) & (steps_left > c["steps_left_1"]))
    action = np.where(inspect, INSPECT, action)
    repair = (pf_next > c["pf_next_1"]) & ((pf_next > c["pf_next_2"]) & ((steps_since_inspection > c["steps_since_inspection_1"]) | (last_outcome == 1)))
    action = np.where(repair, REPAIR, action)
    return action, pf
