# genetic programming, full grammar, seed 3, pruned rule g0289 pruned, population objective 1.0549, mean normalized cost on the 50 test systems 1.0956
PARAMS = {
    # name: (value, low, high, scale)
    "factor_3": (3.33, 0.01, 100.0, "log"),
    "factor_4": (1.42, 0.01, 100.0, "log"),
    "factor_5": (3.21, 0.01, 100.0, "log"),
}

def policy(assets, system, t, memory, c):
    pf = assets['pf']
    repair_gain_3 = assets['repair_gain_3']
    cost_repair = assets['cost_repair']
    cost_inspect = assets['cost_inspect']
    inspection_value_6 = assets['inspection_value_6']
    repair_gain_6 = assets['repair_gain_6']
    campaign_price = system['campaign_price']
    repair = repair_gain_3 > cost_repair
    action = np.full(pf.shape, NO_ACTION)
    inspect = (repair_gain_3 > c['factor_3'] * cost_inspect) & (system_sum(inspection_value_6 + np.maximum(repair_gain_6 - c['factor_4'] * cost_repair, 0)) > c['factor_5'] * campaign_price)
    action = np.where(inspect, INSPECT, action)
    action = np.where(repair, REPAIR, action)
    return (action, pf)
