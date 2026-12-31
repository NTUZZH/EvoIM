# setting owf_1_per_level, cost 53.5947 (standard error 0.12) on the fresh episodes
PARAMS = {
    # name: (value, low, high, scale)
    "cond_mean_1":   (0.00518, 0.00293, 0.383, "log"),
    "value_1":       (0.202,   0.117,   0.488, "linear"),
    "cost_repair_1": (9,       9,       30,    "int"),
    "value_2":       (0.255,   0.105,   0.399, "linear"),
}

def policy(assets, system, t, memory, c):
    cond_mean = assets["cond_mean"]
    p_detect = assets["p_detect"]
    cost_repair = assets["cost_repair"]
    pf = assets["pf"]
    action = np.full(pf.shape, NO_ACTION)
    inspect = (cond_mean > c["cond_mean_1"]) & ((p_detect / (1 + np.abs(cond_mean))) > c["value_1"])
    action = np.where(inspect, INSPECT, action)
    repair = (cost_repair > c["cost_repair_1"]) & ((p_detect / (1 + np.abs(p_detect))) > c["value_2"])
    action = np.where(repair, REPAIR, action)
    return action, pf
