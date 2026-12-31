# genetic programming, full grammar, seed 2, best rule g0273, population objective 1.0566, mean normalized cost on the 50 test systems 1.1002
PARAMS = {
    # name: (value, low, high, scale)
    "factor_1": (0.994,  0.01, 100.0, "log"),
    "factor_2": (0.0103, 0.01, 100.0, "log"),
    "factor_3": (8.36,   0.01, 100.0, "log"),
    "factor_4": (3.46,   0.01, 100.0, "log"),
    "factor_5": (0.105,  0.01, 100.0, "log"),
    "factor_6": (0.0144, 0.01, 100.0, "log"),
    "factor_7": (8.58,   0.01, 100.0, "log"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    risk_wait_3 = assets["risk_wait_3"]
    inspection_value_6 = assets["inspection_value_6"]
    cost_repair = assets["cost_repair"]
    cost_inspect = assets["cost_inspect"]
    campaign_price = system["campaign_price"]
    repair_gain_3 = assets["repair_gain_3"]
    repair_gain_6 = assets["repair_gain_6"]
    repair = (((c["factor_1"] * risk_wait_3) - (c["factor_2"] * inspection_value_6)) > cost_repair) & (system_sum(cost_repair + np.maximum((inspection_value_6 - (c["factor_3"] * cost_inspect)), 0)) > campaign_price)
    action = np.full(pf.shape, NO_ACTION)
    inspect = (repair_gain_3 > (c["factor_4"] * cost_inspect)) & (system_sum(np.maximum((repair_gain_6 - (c["factor_5"] * cost_repair)), 0) + np.maximum(((c["factor_6"] * cost_inspect) - repair_gain_6), 0)) > (c["factor_7"] * campaign_price))
    action = np.where(inspect, INSPECT, action)
    action = np.where(repair, REPAIR, action)
    return action, pf
