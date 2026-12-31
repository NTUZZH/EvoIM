PARAMS = {
    # name: (value, low, high, scale)
    "tau_ins":         (0.201,    1e-06,  0.5,  "log"),
    "tau_rep":         (1.08e-06, 1e-06,  0.5,  "log"),
    "sys_risk_thresh": (0.000188, 0.0001, 0.1,  "log"),
    "imp_weight":      (15.4,     0.1,    20.0, "linear"),
    "time_weight":     (1.42,     0.0,    2.0,  "linear"),
    "max_rep":         (5,        1,      5,    "int"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    importance = assets["importance"]
    pf_sys = system["pf_sys"]
    steps_left = system["steps_left"]

    # Dynamic thresholds adjusted by system risk and remaining time
    risk_factor = np.where(pf_sys > c["sys_risk_thresh"], 0.5, 1.0)
    denom = 1.0 + importance * c["imp_weight"] + steps_left * c["time_weight"]

    thresh_ins = (c["tau_ins"] * risk_factor) / denom
    thresh_rep = (c["tau_rep"] * risk_factor) / denom

    # Determine initial actions
    action = np.where(pf > thresh_ins, 1, 0)

    # Repair logic: detection + pf threshold + high risk requirement
    # Reduced max_rep and added pf_sys check to lower repair costs
    detected = assets["last_outcome"] == 1
    repair_mask = detected & (pf > thresh_rep) & (pf_sys > c["sys_risk_thresh"])

    # Scoring for repairs: combine importance and current pf to handle tail risk
    repair_score = importance * (1.0 + pf)

    # Restrict number of repairs to avoid over-spending and prioritize the most critical components
    repair_indices = top(repair_score, c["max_rep"])

    action = np.where(repair_mask & repair_indices, 2, action)

    return action, pf
