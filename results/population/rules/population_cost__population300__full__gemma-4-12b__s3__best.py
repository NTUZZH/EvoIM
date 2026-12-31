# cost units, Gemma 4 12B, seed 3, best rule c0294, population objective 1.0643, mean normalized cost on the 50 test systems 1.1200
PARAMS = {
    # name: (value, low, high, scale)
    "rep_mult":    (6.16,    0.1,   10.0, "log"),
    "ins_mult":    (3.72,    0.1,   10.0, "log"),
    "risk_limit":  (0.265,   0.001, 0.5,  "log"),
    "risk_weight": (3.51,    0.1,   5.0,  "log"),
    "shared_pen":  (0.00137, 0.0,   2.0,  "linear"),
    "camp_thresh": (3.95,    0.01,  10.0, "log"),
    "force_risk":  (0.341,   0.1,   5.0,  "linear"),
    "look_idx":    (1,       0,     2,    "int"),
}

def policy(assets, system, t, memory, c):
    idx = c["look_idx"]
    # Select the horizon-based gain/value based on the tuned index
    gain = assets["repair_gain_all"]
    val = assets["inspection_value_all"]

    # Conditionals for index selection
    if idx == 0:
        gain = assets["repair_gain_3"]
        val = assets["inspection_value_3"]
    elif idx == 1:
        gain = assets["repair_gain_6"]
        val = assets["inspection_value_6"]
    elif idx == 2:
        gain = assets["repair_gain_12"]
        val = assets["inspection_value_12"]

    # Calculate net benefits
    net_rep = np.maximum(gain - c["shared_pen"] * assets["shared_risk"] +
                         c["risk_weight"] * assets["risk_next"] -
                         c["rep_mult"] * assets["cost_repair"], 0)

    # Inspection is only considered if repair is not chosen
    net_ins = np.where(net_rep > 0, 0,
                        np.maximum(val + c["risk_weight"] * assets["risk_next"] -
                                   c["ins_mult"] * assets["cost_inspect"], 0))

    # Safety checks for high risk
    risk_crit = (assets["risk_next"] > (assets["cost_repair"] * c["force_risk"])) | \
                (assets["pf_next"] > c["risk_limit"])

    # Campaign cost logic
    total_gain = system_sum(net_rep + net_ins)
    can_act = np.where(system["campaign_price"] > 0,
                        (total_gain > (c["camp_thresh"] * system["campaign_price"])) | risk_crit,
                        (total_gain > 0) | risk_crit)

    # Final action mapping
    action = np.where(risk_crit | (net_rep > 0), 2, np.where(net_ins > 0, 1, 0))
    final_action = np.where(can_act, action, 0)

    return final_action, assets["pf"]
