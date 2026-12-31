# cost units, Sonnet, seed 3, pruned rule c0090 pruned, population objective 1.0396, mean normalized cost on the 50 test systems 1.0898
PARAMS = {
    # name: (value, low, high, scale)
    "a":    (3.91,  0.03, 30.0,  "log"),
    "w":    (0.473, 0.01, 10.0,  "log"),
    "b":    (10.2,  0.03, 30.0,  "log"),
    "camp": (3.42,  0.01, 100.0, "log"),
}

def policy(assets, system, t, memory, c):
    kn = system['units'] == 1
    level = assets['level']
    g6 = assets['repair_gain_6']
    rank = np.argsort(np.argsort(-g6, axis=1), axis=1)
    gain = g6 * np.exp(-rank * kn / np.maximum(system['tolerated'], 1))
    hurdle = (c['a'] + (1 - c['a']) * level) * assets['cost_repair']
    net = gain - hurdle - c['w'] * assets['shared_risk']
    repair = net > 0
    value = assets['inspection_value_6'] + 0.5 * assets['risk_wait_6']
    price = c['b'] * assets['cost_inspect']
    collected = system_sum(np.maximum(value - price, 0) * ~repair)
    size = system['n'] / (system['n'] + 2)
    worth = collected > c['camp'] * size * system['campaign_price']
    share = 1 - 0.5 * system['campaign_cost']
    inspect = (value > share * price) & ~repair & worth
    repair = repair
    action = REPAIR * repair + inspect
    return (action, assets['pf'])
