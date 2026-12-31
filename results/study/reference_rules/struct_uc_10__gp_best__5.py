# setting struct_uc_10, cost 52.5563 (standard error 0.16) on the fresh episodes
PARAMS = {
    # name: (value, low, high, scale)
    "p_detect_1":               (0.12,    0.0739, 0.696, "linear"),
    "pf_next_1":                (0.00243, 2e-07,  0.468, "log"),
    "p_detect_2":               (0.433,   0.0739, 0.696, "linear"),
    "steps_since_inspection_1": (-1,      -1,     29,    "int"),
}

def policy(assets, system, t, memory, c):
    p_detect = assets["p_detect"]
    pf_next = assets["pf_next"]
    steps_since_inspection = assets["steps_since_inspection"]
    pf = assets["pf"]
    action = np.full(pf.shape, NO_ACTION)
    inspect = (p_detect > c["p_detect_1"]) & (pf_next > c["pf_next_1"])
    action = np.where(inspect, INSPECT, action)
    repair = (p_detect > c["p_detect_2"]) & (steps_since_inspection > c["steps_since_inspection_1"])
    action = np.where(repair, REPAIR, action)
    return action, pf
