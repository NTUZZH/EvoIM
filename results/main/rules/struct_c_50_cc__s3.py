PARAMS = {
    # name: (value, low, high, scale)
    "num1":          (0.0633,   0.01,   1.0,   "log"),
    "tau_ins":       (0.000495, 0.0001, 0.1,   "log"),
    "tau_rep_det":   (0.0771,   0.0,    0.5,   "linear"),
    "tau_rep_pro":   (0.481,    0.0,    0.5,   "linear"),
    "imp_threshold": (0.00113,  0.0001, 0.1,   "log"),
    "time_decay":    (0.577,    0.0,    1.0,   "linear"),
    "score_weight":  (75.1,     0.0,    100.0, "linear"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    importance = assets["importance"]
    last_outcome = assets["last_outcome"]
    steps_left = system["steps_left"]
    horizon = system["horizon"]

    # Dynamic thresholds for inspection and repair based on importance and remaining time
    time_factor = (steps_left / horizon) * c["time_decay"]
    dynamic_ins_thresh = c["tau_ins"] / (1.0 + c["score_weight"] * importance)

    # Inspection: High importance components with enough time left
    ins_mask = (pf > dynamic_ins_thresh) & (importance > c["imp_threshold"]) & (time_factor > c["num1"])

    # Repair logic:
    # 1. If detected, repair if pf is above threshold
    # 2. If not detected, repair proactively if pf is very high
    # Thresholds are scaled by importance to prioritize critical components
    rep_det_thresh = c["tau_rep_det"] / (1.0 + c["score_weight"] * importance)
    rep_pro_thresh = c["tau_rep_pro"] / (1.0 + c["score_weight"] * importance)

    is_rep_det = (last_outcome == 1) & (pf > rep_det_thresh)
    is_rep_pro = (last_outcome != 1) & (pf > rep_pro_thresh)

    repair_mask = is_rep_det | is_rep_pro

    # Action assignment: Repair takes precedence over Inspection
    action = np.where(ins_mask, 1, 0)
    action = np.where(repair_mask, 2, action)

    # Priority is probability of failure to address high-risk components first
    return action, pf
