# setting owf_5_per_level, cost 257.89 (standard error 0.25) on the fresh episodes
PARAMS = {
    # name: (value, low, high, scale)
    "p_detect_1":               (0.206,   0.111, 0.73,  "linear"),
    "steps_since_inspection_1": (0,       -1,    19,    "int"),
    "pf_next_1":                (0.00022, 2e-07, 0.387, "log"),
    "count_1":                  (9,       1,     10,    "int"),
    "p_detect_2":               (0.111,   0.111, 0.73,  "linear"),
    "steps_since_repair_1":     (17,      -1,    19,    "int"),
}

def policy(assets, system, t, memory, c):
    p_detect = assets["p_detect"]
    steps_since_inspection = assets["steps_since_inspection"]
    pf_next = assets["pf_next"]
    steps_since_repair = assets["steps_since_repair"]
    last_outcome = assets["last_outcome"]
    pf = assets["pf"]
    action = np.full(pf.shape, NO_ACTION)
    inspect = (p_detect > c["p_detect_1"]) & ((steps_since_inspection > c["steps_since_inspection_1"]) & ((pf_next > c["pf_next_1"]) & top(p_detect, c["count_1"], p_detect > c["p_detect_2"])))
    action = np.where(inspect, INSPECT, action)
    repair = (steps_since_repair < c["steps_since_repair_1"]) & (last_outcome == 1)
    action = np.where(repair, REPAIR, action)
    return action, pf
