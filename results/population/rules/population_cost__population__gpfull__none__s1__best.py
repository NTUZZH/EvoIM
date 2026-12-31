# genetic programming, full grammar, seed 1, best rule g0262, population objective 1.0655, mean normalized cost on the 50 test systems 1.1360
PARAMS = {
    # name: (value, low, high, scale)
    "factor_1": (1.02,   0.01,    100.0,  "log"),
    "factor_2": (0.193,  0.01,    100.0,  "log"),
    "factor_3": (0.109,  0.01,    100.0,  "log"),
    "factor_4": (0.0313, 0.01,    100.0,  "log"),
    "factor_5": (5.53,   0.01,    100.0,  "log"),
    "value_1":  (6.0,    -1290.0, 7310.0, "linear"),
    "share_1":  (0.962,  0.01,    1.0,    "log"),
    "factor_6": (0.176,  0.01,    100.0,  "log"),
    "factor_7": (1.1,    0.01,    100.0,  "log"),
    "factor_8": (0.812,  0.01,    100.0,  "log"),
    "factor_9": (13.9,   0.01,    100.0,  "log"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    risk_wait_3 = assets["risk_wait_3"]
    cost_repair = assets["cost_repair"]
    importance = assets["importance"]
    inspection_value_6 = assets["inspection_value_6"]
    cost_inspect = assets["cost_inspect"]
    campaign_price = system["campaign_price"]
    repair_gain_6 = assets["repair_gain_6"]
    cost_failure = assets["cost_failure"]
    n = system["n"]
    repair = (risk_wait_3 > (c["factor_1"] * cost_repair)) & (system_sum(np.minimum(cost_repair, importance) + np.maximum((inspection_value_6 - (c["factor_2"] * cost_inspect)), 0)) > (c["factor_3"] * campaign_price))
    action = np.full(pf.shape, NO_ACTION)
    inspect = ((system_sum(np.maximum((repair_gain_6 - (c["factor_4"] * importance)), 0) + (inspection_value_6 - (c["factor_5"] * cost_inspect))) > c["value_1"]) & top(pf * (cost_failure * importance), np.maximum(1, c["share_1"] * n), (pf * (cost_failure * importance)) > (c["factor_6"] * cost_inspect))) & (system_sum(np.maximum((inspection_value_6 - (c["factor_7"] * repair_gain_6)), 0) + np.maximum((repair_gain_6 - (c["factor_8"] * importance)), 0)) > (c["factor_9"] * campaign_price))
    action = np.where(inspect, INSPECT, action)
    action = np.where(repair, REPAIR, action)
    return action, pf
