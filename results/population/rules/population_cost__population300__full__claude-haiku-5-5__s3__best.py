# cost units, Haiku, seed 3, best rule c0100, population objective 1.0616, mean normalized cost on the 50 test systems 1.0955
PARAMS = {
    # name: (value, low, high, scale)
    "a":    (11.7,    0.03, 30.0, "log"),
    "b":    (7.97,    0.03, 30.0, "log"),
    "d":    (3.98,    0.0,  5.0,  "linear"),
    "g":    (1.18,    0.0,  3.0,  "linear"),
    "e":    (0.00371, 0.0,  2.0,  "linear"),
    "l":    (1.29,    0.0,  3.0,  "linear"),
    "camp": (4.64,    0.1,  10.0, "log"),
}

def policy(assets, system, t, memory, c):
    urg = np.maximum(assets["risk_wait_3"], 0) + np.maximum(assets["risk_next"], 0)
    w = 1 + c["l"] * assets["level"]
    push = c["d"] * urg * w
    gain = assets["repair_gain_6"] + c["e"] * assets["repair_gain_all"] - assets["shared_risk"] + push
    net_r = gain - c["a"] * assets["cost_repair"] * w
    value = assets["inspection_value_6"] + c["g"] * urg * w
    net_i = value - c["b"] * assets["cost_inspect"]
    repair = net_r > 0
    inspect = (net_i > 0) & ~repair
    pos = np.maximum(net_r, 0) + np.maximum(net_i, 0)
    worth = system_sum(pos) > c["camp"] * system["campaign_price"]
    action = np.where(repair, 2, np.where(inspect, 1, 0))
    action = np.where(worth, action, 0)
    return action, assets["pf"]
