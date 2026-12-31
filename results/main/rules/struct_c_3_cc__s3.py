PARAMS = {
    # name: (value, low, high, scale)
    "num1":           (7.93,   1.0,    100.0, "log"),
    "tau_rep_det":    (0.0377, 0.0,    0.5,   "linear"),
    "tau_ins_risk":   (0.0261, 0.0001, 0.2,   "log"),
    "imp_mult":       (169.0,  1.0,    200.0, "linear"),
    "rep_imp_thresh": (0.4,    0.0,    1.0,   "linear"),
    "pf_rep_thresh":  (0.104,  0.01,   0.5,   "linear"),
    "min_steps_left": (5,      0,      30,    "int"),
    "max_actions":    (3,      1,      3,     "int"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    pf_next = assets["pf_next"]
    imp = assets["importance"]
    last_outcome = assets["last_outcome"]

    # Identify repair candidates
    is_detected = (last_outcome == 1)
    should_repair = (is_detected & (pf > c["tau_rep_det"])) | \
                     ((imp > c["rep_imp_thresh"]) & (pf_next > c["pf_rep_thresh"]))

    # Identify inspection candidates
    risk_score = pf_next * imp * c["imp_mult"]
    should_inspect = (risk_score > c["tau_ins_risk"]) & \
                      (~should_repair) & \
                      (system["steps_left"] > c["min_steps_left"])

    # Assign raw actions
    raw_action = np.where(should_repair, 2, np.where(should_inspect, 1, 0))

    # Score actions to pick the best one per system (campaign cost mitigation)
    # Weights: Repair (high) > Inspect (medium) > No Action (low)
    action_scores = np.where(raw_action == 2, c["num1"], np.where(raw_action == 1, 1.0, -1.0))
    final_scores = action_scores + imp

    # Select top action to avoid multiple actions in one step
    selected_mask = top(final_scores, c["max_actions"])
    action = np.where(selected_mask, raw_action, 0)

    return action, pf
