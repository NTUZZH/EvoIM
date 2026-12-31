# cost units, Sonnet, seed 2, short rule c0039, population objective 1.0660, mean normalized cost on the 50 test systems 1.1159
PARAMS = {
    # name: (value, low, high, scale)
    "tau_ins":  (1.09,   0.001,  1000.0, "log"),
    "tau_gain": (38.2,   0.1,    1000.0, "log"),
    "tau_det":  (0.482,  0.0001, 100.0,  "log"),
    "e_ins":    (4,      0,      7,      "int"),
    "w_ahead":  (0.0764, 0.0,    3.0,    "linear"),
    "tau_val":  (994.0,  0.1,    1000.0, "log"),
}

def policy(assets, system, t, memory, c):
    level = assets["cost_failure"] * assets["importance"] * assets["pf"]
    # add the expected growth of the risk over the next steps without action
    ahead = level + c["w_ahead"] * np.maximum(assets["risk_wait_6"], 0)
    detected = assets["last_outcome"] == 1
    net_gain = assets["repair_gain_12"] - assets["shared_risk"]
    repair = (detected & (ahead > c["tau_det"] * assets["cost_repair"])) | (net_gain > c["tau_gain"] * assets["cost_repair"])

    # value of inspecting beyond its price (risk level or information value), none for components that are repaired
    by_level = ahead - c["tau_ins"] * assets["cost_inspect"]
    by_value = assets["inspection_value_all"] - c["tau_val"] * assets["cost_inspect"]
    excess = np.maximum(np.maximum(by_level, by_value), 0) * ~repair

    # open a campaign if a repair pays it anyway or the pooled excess justifies it
    paid = np.any(repair, axis=1, keepdims=True)
    worthwhile = paid | (system_sum(excess) > 0.5 * system["campaign_price"])
    inspect = (excess > 0) & worthwhile & (system["steps_left"] > c["e_ins"])

    action = REPAIR * repair + INSPECT * inspect
    return action, assets["pf"]
