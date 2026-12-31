# genetic programming, full grammar, seed 3, best rule g0289, population objective 1.0557, mean normalized cost on the 50 test systems 1.0942
PARAMS = {
    # name: (value, low, high, scale)
    "factor_1": (0.985, 0.01, 100.0, "log"),
    "factor_2": (0.693, 0.01, 100.0, "log"),
    "factor_3": (3.24,  0.01, 100.0, "log"),
    "factor_4": (1.48,  0.01, 100.0, "log"),
    "factor_5": (2.68,  0.01, 100.0, "log"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    repair_gain_3 = assets["repair_gain_3"]
    cost_repair = assets["cost_repair"]
    cost_failure = assets["cost_failure"]
    cost_inspect = assets["cost_inspect"]
    inspection_value_6 = assets["inspection_value_6"]
    repair_gain_6 = assets["repair_gain_6"]
    campaign_price = system["campaign_price"]
    repair = repair_gain_3 > (c["factor_1"] * cost_repair)
    action = np.full(pf.shape, NO_ACTION)
    inspect = (np.minimum(repair_gain_3, (c["factor_2"] * cost_failure)) > (c["factor_3"] * cost_inspect)) & (system_sum(np.maximum(inspection_value_6, 0) + np.maximum((repair_gain_6 - (c["factor_4"] * cost_repair)), 0)) > (c["factor_5"] * campaign_price))
    action = np.where(inspect, INSPECT, action)
    action = np.where(repair, REPAIR, action)
    return action, pf
