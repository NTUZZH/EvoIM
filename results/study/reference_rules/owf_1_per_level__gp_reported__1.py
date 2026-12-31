# setting owf_1_per_level, cost 52.9487 (standard error 0.12) on the fresh episodes
PARAMS = {
    # name: (value, low, high, scale)
    "value_1": (0.199, 0.0,    0.699, "linear"),
    "value_2": (0.119, 0.0161, 0.527, "linear"),
}

def policy(assets, system, t, memory, c):
    p_detect = assets["p_detect"]
    importance = assets["importance"]
    steps_since_inspection = assets["steps_since_inspection"]
    pf = assets["pf"]
    action = np.full(pf.shape, NO_ACTION)
    inspect = (p_detect * np.minimum(importance, system_max(steps_since_inspection))) > c["value_1"]
    action = np.where(inspect, INSPECT, action)
    repair = (p_detect * p_detect) > c["value_2"]
    action = np.where(repair, REPAIR, action)
    return action, pf
