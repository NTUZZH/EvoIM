# cost units, Sonnet, seed 2, pruned rule c0059 pruned, population objective 1.0627, mean normalized cost on the 50 test systems 1.0705
PARAMS = {
    # name: (value, low, high, scale)
    "tau_gain": (408.0,  0.1,    1000.0, "log"),
    "tau_det":  (0.577,  0.0001, 100.0,  "log"),
    "e_ins":    (5,      0,      7,      "int"),
    "k_camp":   (0.669,  0.001,  30.0,   "log"),
    "w_wait":   (0.0647, 0.001,  30.0,   "log"),
    "tau_wind": (3.0,    0.1,    1000.0, "log"),
    "w_long":   (0.3,    0.0,    1.0,    "linear"),
}

def policy(assets, system, t, memory, c):
    now = assets['cost_failure'] * assets['importance'] * assets['pf']
    level = now + c['w_wait'] * assets['risk_wait_6']
    left = system['steps_left']
    detected = assets['last_outcome'] == 1
    gain, tau_gain, tau_det = (assets['repair_gain_12'], c['tau_gain'], c['tau_det'])
    wind = system['tolerated'] == 0
    if wind:
        gain = (1 - c['w_long']) * assets['repair_gain_6'] + c['w_long'] * assets['repair_gain_all']
        tau_gain, tau_det = (c['tau_wind'], c['tau_det'])
    net_gain = gain
    repair = detected & (level > tau_det * assets['cost_repair']) | (net_gain > tau_gain * assets['cost_repair'])
    score = level
    excess = np.maximum(score - assets['cost_inspect'], 0)
    worthwhile = system_sum(excess) > c['k_camp'] * system['campaign_price']
    inspect = (excess > 0) & worthwhile & (left > c['e_ins'])
    action = np.where(repair, REPAIR, np.where(inspect, INSPECT, NO_ACTION))
    return (action, assets['pf'])
