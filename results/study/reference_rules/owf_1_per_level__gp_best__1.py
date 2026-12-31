# setting owf_1_per_level, cost 52.8734 (standard error 0.12) on the fresh episodes
PARAMS = {
    # name: (value, low, high, scale)
    "value_1":    (0.2,   0.0,    0.699, "linear"),
    "value_2":    (0.482, 0.125,  0.699, "linear"),
    "p_detect_1": (0.346, 0.127,  0.726, "linear"),
    "value_3":    (0.209, 0.0161, 0.527, "linear"),
}

def policy(assets, system, t, memory, c):
    p_detect = assets["p_detect"]
    importance = assets["importance"]
    steps_since_inspection = assets["steps_since_inspection"]
    pf = assets["pf"]
    action = np.full(pf.shape, NO_ACTION)
    inspect = (p_detect * np.minimum(importance, system_max(steps_since_inspection))) > c["value_1"]
    action = np.where(inspect, INSPECT, action)
    repair = ((importance * p_detect) > c["value_2"]) | ((p_detect > c["p_detect_1"]) | ((p_detect * p_detect) > c["value_3"]))
    action = np.where(repair, REPAIR, action)
    return action, pf
