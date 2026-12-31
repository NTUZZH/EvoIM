# cost units, EvoIM-12B, seed 2, best rule c0244, population objective 1.0954, mean normalized cost on the 50 test systems 1.1452
PARAMS = {
    # name: (value, low, high, scale)
    "a":         (2.58,  0.03, 30.0, "log"),
    "b":         (2.76,  0.03, 30.0, "log"),
    "c":         (2.54,  0.01, 10.0, "log"),
    "look":      (1,     0,    3,    "int"),
    "pf_limit":  (0.001, 0.0,  1.0,  "linear"),
    "risk_mult": (3.57,  0.1,  5.0,  "linear"),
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

    # Only repair if pf is high enough to justify the risk/cost trade-off
    net_repair = np.where((gain - c["a"] * assets["cost_repair"]) > 0,
                            np.where(assets["pf"] > c["pf_limit"], gain - c["a"] * assets["cost_repair"], 0), 0)
    net_inspect = np.where(net_repair > 0, 0, np.maximum(value - c["b"] * assets["cost_inspect"], 0))

    # Use importance and risk_mult to weight the scores
    risk_score = assets["risk_next"] * assets["importance"] * c["risk_mult"]
    worth = system_sum(net_repair + net_inspect + risk_score) > c["c"] * system["campaign_price"]

    action = np.where(net_repair > 0, REPAIR, np.where(net_inspect > 0, INSPECT, NO_ACTION))
    return np.where(worth, action, NO_ACTION), gain + value
