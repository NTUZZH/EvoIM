# cost units, Sonnet, seed 1, pruned rule c0088 pruned, population objective 1.0415, mean normalized cost on the 50 test systems 1.0728
PARAMS = {
    # name: (value, low, high, scale)
    "w_fut":  (0.0679, 0.001, 3.0,   "log"),
    "k_ins":  (3.19,   0.005, 100.0, "log"),
    "a_ins":  (1.12,   0.2,   1.3,   "linear"),
    "k_camp": (1.94,   0.001, 100.0, "log"),
    "a_wind": (2.14,   0.2,   10.0,  "log"),
    "urg":    (4.07,   0.0,   10.0,  "linear"),
    "b_wind": (1.45,   0.1,   20.0,  "log"),
    "camp_w": (2.11,   0.03,  10.0,  "log"),
    "w_exp":  (0.3,    0.001, 10.0,  "log"),
}

def policy(assets, system, t, memory, c):
    cr = assets['cost_repair']
    ci = assets['cost_inspect']
    active = system['steps_left'] > 1
    present = assets['cost_failure'] * assets['importance'] * assets['pf']
    if system['units'] == 1:
        exposure = present + c['w_fut'] * assets['risk_wait_6']
        repair = active & (exposure > cr)
        threshold = c['k_ins'] * cr * np.exp(c['a_ins'] * np.log(ci / cr))
        inspect = active & ~repair & (exposure > threshold)
        worth = np.any(repair, axis=1, keepdims=True) | (system_sum(np.where(inspect, exposure, 0)) > c['k_camp'] * system['campaign_price'])
        action = worth * (REPAIR * repair + inspect)
    else:
        net_r = assets['repair_gain_3'] + c['urg'] * assets['risk_next'] - c['a_wind'] * cr
        net_i = np.maximum(assets['inspection_value_6'] + c['w_exp'] * present - c['b_wind'] * ci, 0)
        repair = net_r > 0
        inspect = active & ~repair & (net_i > 0)
        free = repair
        total = system_sum(net_i)
        worth = total > c['camp_w'] * system['campaign_price']
        action = np.where(worth | free, REPAIR * repair + inspect, NO_ACTION)
    return (action, assets['pf'])
