# cost units, Gemma 4 12B, seed 1, best rule c0255, population objective 1.0986, mean normalized cost on the 50 test systems 1.1458
PARAMS = {
    # name: (value, low, high, scale)
    "num1":       (0.0445, 0.001, 1.0,  "log"),
    "rep_thresh": (3.4,    0.1,   10.0, "log"),
    "ins_thresh": (1.38,   0.1,   10.0, "log"),
    "risk_mult":  (4.97,   0.1,   5.0,  "log"),
    "camp_mult":  (3.21,   0.1,   5.0,  "log"),
    "look":       (1,      0,     4,    "int"),
    "risk_aggro": (1.8,    0.1,   10.0, "log"),
    "safety_mar": (0.9,    0.1,   10.0, "log"),
}

def policy(assets, system, t, memory, c):
    gain = assets["repair_gain_3"]
    value = assets["inspection_value_3"]
    if c["look"] == 1:
        gain = assets["repair_gain_6"]
        value = assets["inspection_value_6"]
    elif c["look"] == 2:
        gain = assets["repair_gain_12"]
        value = assets["inspection_value_12"]
    else:
        gain = assets["repair_gain_all"]
        value = assets["inspection_value_all"]

    net_repair = np.maximum(gain - c["rep_thresh"] * assets["cost_repair"], 0)
    net_inspect = np.maximum(value - c["ins_thresh"] * assets["cost_inspect"], 0)

    risk_factor = assets["risk_next"] * c["risk_mult"]
    action = np.where(net_repair > 0, 2, np.where(net_inspect > 0, 1, 0))

    # Adjusted risk trigger: lower threshold for risk-based repairs and higher gain requirement
    repair_risk = (risk_factor > assets["cost_repair"] * c["safety_mar"]) & (gain > assets["cost_repair"] * c["risk_aggro"])
    action = np.where(repair_risk, 2, action)

    action = np.where(assets["shared_risk"] < 0, action, np.where(net_repair > 0, 2, action))

    total_benefit = system_sum(net_repair + net_inspect)
    can_act = total_benefit > (system["campaign_price"] * c["camp_mult"])
    extreme_risk = risk_factor > (assets["cost_failure"] * c["num1"])
    final_action = np.where(can_act | extreme_risk, action, 0)

    return final_action, assets["pf"]
