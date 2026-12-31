PARAMS = {
    # name: (value, low, high, scale)
    "num1":              (0.152,   0.15,  15.0, "log"),
    "risk_threshold":    (0.00267, 0.001, 0.1,  "log"),
    "rep_threshold":     (0.00104, 0.001, 0.1,  "log"),
    "importance_weight": (0.103,   0.1,   1.0,  "linear"),
    "time_decay":        (0.173,   0.0,   0.2,  "linear"),
    "insp_penalty":      (0.692,   0.1,   1.0,  "linear"),
    "rep_multiplier":    (2.42,    0.5,   3.0,  "linear"),
    "lvl1_risk_mult":    (0.624,   0.1,   1.0,  "linear"),
    "lvl1_inspect_bias": (0.0997,  0.0,   0.1,  "linear"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    pf_next = assets["pf_next"]
    last_outcome = assets["last_outcome"]
    level = assets["level"]
    importance = assets["importance"]
    steps_left = system["steps_left"]

    # Risk score reflects probability of failure weighted by importance and time since last inspection
    risk_score = (pf + pf_next) * importance * c["importance_weight"] * (1.0 - assets["steps_since_inspection"] * c["insp_penalty"])

    # Dynamic threshold for inspection
    dynamic_threshold = c["risk_threshold"] * (1.0 - t * c["time_decay"])

    # Repair logic: only if detected and pf is significant
    repair_req = (last_outcome == 1) & (pf * c["rep_multiplier"] > c["rep_threshold"])
    action = np.where(repair_req, 2, 0)

    # Inspection logic: Level 1 needs much lower risk to trigger due to higher cost, but we lower the barrier slightly
    # To reduce risk cost, we ensure Level 1 is inspected more aggressively when pf is high
    threshold_adj = np.where(level == 1, c["num1"] * c["lvl1_risk_mult"], 1.0)
    should_inspect = (risk_score > (dynamic_threshold * threshold_adj)) & (steps_left > 1)

    # Aggressive inspection for high pf level 1 to minimize risk
    should_inspect = np.where(level == 1 & (pf > c["lvl1_inspect_bias"]), True, should_inspect)

    # Final action assignment
    can_inspect = (level == 0) | (level == 1)
    action = np.where(can_inspect & should_inspect & (action == 0), 1, action)

    # Priority is the failure probability weighted by importance
    priority = pf * importance

    return action, priority
