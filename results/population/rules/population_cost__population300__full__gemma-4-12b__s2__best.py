# cost units, Gemma 4 12B, seed 2, best rule c0271, population objective 1.0804, mean normalized cost on the 50 test systems 1.1111
PARAMS = {
    # name: (value, low, high, scale)
    "a":         (4.48,  0.1, 10.0, "log"),
    "b":         (2.59,  0.1, 10.0, "log"),
    "c":         (1.6,   0.1, 10.0, "log"),
    "imp_w":     (0.85,  0.0, 5.0,  "linear"),
    "pf_w":      (1.15,  0.0, 5.0,  "linear"),
    "look":      (1,     0,   4,    "int"),
    "risk_mult": (0.6,   0.1, 2.0,  "linear"),
    "risk_buf":  (0.267, 0.1, 10.0, "log"),
}

def policy(assets, system, t, memory, c):
    gain = assets["repair_gain_all"]
    value = assets["inspection_value_all"]

    if c["look"] == 0:
        gain = assets["repair_gain_3"]
        value = assets["inspection_value_3"]
    elif c["look"] == 1:
        gain = assets["repair_gain_6"]
        value = assets["inspection_value_6"]
    elif c["look"] == 2:
        gain = assets["repair_gain_12"]
        value = assets["inspection_value_12"]

    # Score based on expected gain, current risk, and internal component state
    score_rep = gain + assets["risk_next"] + c["imp_w"] * assets["importance"] + c["pf_w"] * assets["pf"]
    score_ins = value + assets["risk_next"] + c["imp_w"] * assets["importance"] + c["pf_w"] * assets["pf"]

    # Net benefit adjusted by costs
    net_repair = np.maximum(score_rep - c["a"] * assets["cost_repair"], 0)
    net_inspect = np.where(net_repair > 0, 0, np.maximum(score_ins - c["b"] * assets["cost_inspect"], 0))

    # Action selection: Priority is repair, then inspection
    # Added risk_trigger to address high risk cost in specific small/high-importance systems
    risk_trigger = assets["risk_next"] > c["risk_buf"] * assets["cost_repair"]
    repair_req = (net_repair > 0) | risk_trigger
    action = np.where(repair_req, 2, np.where(net_inspect > 0, 1, 0))

    # Campaign logic
    total_benefit = system_sum(net_repair + net_inspect)
    worth = total_benefit > c["c"] * system["campaign_price"] * (1.0 + c["risk_mult"])
    final_action = np.where(worth, action, 0)

    return final_action, gain + value
