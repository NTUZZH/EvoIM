PARAMS = {
    # name: (value, low, high, scale)
    "num1":              (5,     1,   5,   "int"),
    "num2":              (2,     1,   4,   "int"),
    "p_replace_thresh":  (0.857, 0.0, 1.0, "linear"),
    "p_repair_thresh":   (0.397, 0.0, 1.0, "linear"),
    "obs_repair_thresh": (2,     1,   4,   "int"),
    "risk_weight_obs":   (0.138, 0.0, 1.0, "linear"),
    "risk_weight_p3":    (0.763, 0.0, 1.0, "linear"),
    "risk_weight_p2":    (0.365, 0.0, 1.0, "linear"),
    "ins_freq_limit":    (32,    1,   50,  "int"),
}

def policy(assets, system, t, memory, c):
    obs = assets["obs"]
    p4 = assets["p_state4"]
    p3 = assets["p_state3"]
    p2 = assets["p_state2"]
    obs_prev = memory.get("obs_prev", np.zeros_like(obs))
    forced = (obs == c["num1"]) & (obs_prev == c["num1"])
    risk_score = p4 + (p3 * c["risk_weight_p3"]) + (p2 * c["risk_weight_p2"]) + (obs * c["risk_weight_obs"])
    action = np.where(forced | (p4 > c["p_replace_thresh"]), c["num1"], 0)
    action = np.where((risk_score > c["p_repair_thresh"]) & (action == 0) & (obs >= c["obs_repair_thresh"]), c["num2"], action)
    inspect_cond = (p4 < c["p_replace_thresh"]) & (obs > 0) & (action == 0) & (risk_score < c["p_repair_thresh"])
    action = np.where(inspect_cond, 1, action)
    action = np.where((t % c["ins_freq_limit"] == 0) & (action == 0), 1, action)
    memory["obs_prev"] = obs.copy()
    priority = p4 * c["num1"] + p3 * 2 + p2 * 1 + (obs * 0.5)
    return action, priority
