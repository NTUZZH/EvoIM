# searched for pop_test_struct_uc_17 alone, 400 calls, Gemma
PARAMS = {
    # name: (value, low, high, scale)
    "num1":             (0.447,   0.01, 1.0,  "log"),
    "risk_weight_next": (0.998,   0.0,  1.0,  "linear"),
    "risk_weight_wait": (0.241,   0.0,  1.0,  "linear"),
    "pf_penalty":       (0.722,   0.0,  1.0,  "linear"),
    "rep_cost_mult":    (0.689,   0.0,  1.0,  "linear"),
    "ins_cost_mult":    (9.49,    0.0,  10.0, "linear"),
    "rep_threshold":    (0.0337,  0.0,  0.5,  "linear"),
    "ins_threshold":    (0.00231, 0.0,  0.1,  "linear"),
    "camp_thresh":      (0.462,   0.0,  1.0,  "linear"),
    "urgent_mult":      (2.92,    1.0,  5.0,  "linear"),
}

def policy(assets, system, t, memory, c):
    gain_rep = (assets["repair_gain_3"] + assets["repair_gain_6"] +
                 assets["repair_gain_12"] + assets["repair_gain_all"]) * c["num1"]
    gain_ins = (assets["inspection_value_3"] + assets["inspection_value_6"] +
                 assets["inspection_value_12"] + assets["inspection_value_all"]) * c["num1"]

    risk_score = (c["risk_weight_next"] * assets["risk_next"] +
                   c["risk_weight_wait"] * assets["risk_wait_all"] -
                   c["pf_penalty"] * assets["pf"])

    net_rep = np.maximum(gain_rep + risk_score - c["rep_cost_mult"] * assets["cost_repair"], 0)
    net_ins = np.maximum(gain_ins + risk_score - c["ins_cost_mult"] * assets["cost_inspect"], 0)

    is_rep = (net_rep > net_ins) & (net_rep > 0) & (assets["pf"] > c["rep_threshold"])
    is_ins = (net_ins > 0) & (~is_rep) & (assets["pf"] > c["ins_threshold"])

    action = np.where(is_rep, 2, np.where(is_ins, 1, 0))

    total_gain = system_sum(np.maximum(net_rep, net_ins))
    worth_campaign = total_gain > (c["camp_thresh"] * system["campaign_price"])

    urgent_rep = (net_rep > assets["risk_next"] * c["urgent_mult"]) & (assets["pf"] > 0.5)

    final_action = np.where(worth_campaign | urgent_rep, action, 0)

    return final_action, assets["pf"]
