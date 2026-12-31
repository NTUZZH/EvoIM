# genetic programming, full grammar, seed 2, pruned rule g0273 pruned, population objective 1.0539, mean normalized cost on the 50 test systems 1.1018
PARAMS = {
    # name: (value, low, high, scale)
    "factor_4": (3.33,   0.01, 100.0, "log"),
    "factor_5": (0.0927, 0.01, 100.0, "log"),
    "factor_7": (9.13,   0.01, 100.0, "log"),
}

def policy(assets, system, t, memory, c):
    pf = assets['pf']
    risk_wait_3 = assets['risk_wait_3']
    cost_repair = assets['cost_repair']
    cost_inspect = assets['cost_inspect']
    campaign_price = system['campaign_price']
    repair_gain_3 = assets['repair_gain_3']
    repair_gain_6 = assets['repair_gain_6']
    repair = risk_wait_3 > cost_repair
    action = np.full(pf.shape, NO_ACTION)
    inspect = (repair_gain_3 > c['factor_4'] * cost_inspect) & (system_sum(repair_gain_6 - c['factor_5'] * cost_repair) > c['factor_7'] * campaign_price)
    action = np.where(inspect, INSPECT, action)
    action = np.where(repair, REPAIR, action)
    return (action, pf)
