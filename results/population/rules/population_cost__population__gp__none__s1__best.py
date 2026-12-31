# genetic programming, seed 1, best rule g0127, population objective 1.1151, mean normalized cost on the 50 test systems 1.1440
PARAMS = {
    # name: (value, low, high, scale)
    "factor_1": (2.68,   0.01, 100.0, "log"),
    "factor_2": (0.0342, 0.01, 100.0, "log"),
    "factor_3": (0.772,  0.01, 100.0, "log"),
    "factor_4": (3.02,   0.01, 100.0, "log"),
    "factor_5": (2.56,   0.01, 100.0, "log"),
    "factor_6": (0.713,  0.01, 100.0, "log"),
    "factor_7": (0.12,   0.01, 100.0, "log"),
}

def policy(assets, system, t, memory, c):
    inspection_value_6 = assets["inspection_value_6"]
    cost_inspect = assets["cost_inspect"]
    repair_gain_3 = assets["repair_gain_3"]
    repair_gain_6 = assets["repair_gain_6"]
    cost_repair = assets["cost_repair"]
    campaign_price = system["campaign_price"]
    importance = assets["importance"]
    units = system["units"]
    pf = assets["pf"]
    action = np.full(pf.shape, NO_ACTION)
    inspect = (inspection_value_6 > (c["factor_1"] * cost_inspect)) & (system_sum(np.maximum((inspection_value_6 - (c["factor_2"] * repair_gain_3)), 0) + np.maximum((repair_gain_6 - (c["factor_3"] * cost_repair)), 0)) > (c["factor_4"] * campaign_price))
    action = np.where(inspect, INSPECT, action)
    repair = (repair_gain_6 > (c["factor_5"] * cost_repair)) & (system_sum(np.maximum((inspection_value_6 - (c["factor_6"] * cost_inspect)), 0) + np.maximum((repair_gain_6 - (c["factor_7"] * importance)), 0)) > units)
    action = np.where(repair, REPAIR, action)
    return action, pf
