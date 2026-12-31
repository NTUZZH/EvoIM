# searched for pop_test_struct_uc_01 alone, 400 calls, Gemma
PARAMS = {
    # name: (value, low, high, scale)
    "num1":          (12,   1,   12,  "int"),
    "num2":          (8,    1,   12,  "int"),
    "repair_mult":   (2.12, 0.1, 5.0, "linear"),
    "inspect_mult":  (3.9,  0.1, 5.0, "linear"),
    "campaign_mult": (2.0,  0.5, 2.0, "linear"),
    "look_ahead":    (12,   1,   12,  "int"),
}

def policy(assets, system, t, memory, c):
    # Select look-ahead metrics based on the look_ahead parameter
    gain = assets["repair_gain_6"] if c["look_ahead"] == c["num1"] else (assets["repair_gain_12"] if c["look_ahead"] == c["num2"] else assets["repair_gain_all"])
    value = assets["inspection_value_6"] if c["look_ahead"] == c["num1"] else (assets["inspection_value_12"] if c["look_ahead"] == c["num2"] else assets["inspection_value_all"])

    # Calculate net benefits with multipliers to tune the sensitivity of actions
    # Reduced repair_mult to decrease the cost penalty of repairs
    net_repair = np.maximum(gain - assets["shared_risk"] - c["repair_mult"] * assets["cost_repair"], 0)
    net_inspect = np.where(net_repair > 0, 0, np.maximum(value - c["inspect_mult"] * assets["cost_inspect"], 0))

    # Campaign check
    total_benefit = system_sum(net_repair + net_inspect)
    worth = np.where(system["campaign_price"] > 0,
                      total_benefit > c["campaign_mult"] * system["campaign_price"],
                      np.ones((system["units"], 1)))

    action = np.where(net_repair > 0, 2, np.where(net_inspect > 0, 1, 0))
    return np.where(worth, action, 0), assets["pf"]
