# cost units, EvoIM-12B, seed 1, best rule c0085, population objective 1.1257, mean normalized cost on the 50 test systems 1.1669
PARAMS = {
    # name: (value, low, high, scale)
    "a":              (2.58,   0.03, 30.0, "log"),
    "b":              (2.76,   0.03, 30.0, "log"),
    "c":              (2.54,   0.01, 10.0, "log"),
    "look":           (1,      0,    3,    "int"),
    "risk_threshold": (0.0005, 0.0,  1.0,  "linear"),
}

def policy(assets, system, t, memory, c):
    gain = assets["repair_gain_3"]
    if c["look"] == 1:
        gain = assets["repair_gain_6"]
    if c["look"] == 2:
        gain = assets["repair_gain_12"]
    if c["look"] > 2:
        gain = assets["repair_gain_all"]
    value = assets["inspection_value_3"]
    if c["look"] == 1:
        value = assets["inspection_value_6"]
    if c["look"] == 2:
        value = assets["inspection_value_12"]
    if c["look"] > 2:
        value = assets["inspection_value_all"]

    net_repair = np.maximum(gain - c["a"] * assets["cost_repair"], 0)
    net_inspect = np.where(net_repair > 0, 0, np.maximum(value - c["b"] * assets["cost_inspect"], 0))

    # Only consider actions if they provide a significant reduction in risk
    is_efficient = (net_repair + net_inspect) > c["risk_threshold"]
    worth = system_sum(net_repair + net_inspect) > c["c"] * system["campaign_price"]

    action = np.where(net_repair > 0, REPAIR, np.where(net_inspect > 0, INSPECT, NO_ACTION))
    action = np.where(is_efficient, action, NO_ACTION)

    return np.where(worth, action, NO_ACTION), gain + value
