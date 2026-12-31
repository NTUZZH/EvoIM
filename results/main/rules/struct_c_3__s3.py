PARAMS = {
    # name: (value, low, high, scale)
    "tau_ins":       (1.91e-05, 1e-06, 1.0, "log"),
    "tau_rep":       (0.0347,   0.01,  0.5, "linear"),
    "imp_threshold": (0.000648, 0.0,   1.0, "linear"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    pf_next = assets["pf_next"]
    importance = assets["importance"]
    detected = assets["last_outcome"] == 1

    # Linear time weight
    time_weight = 1.0 - (t / system["horizon"])
    dynamic_imp = importance * time_weight

    # Inspection logic: score based on risk and time remaining
    score_ins = pf_next * dynamic_imp
    action = np.where(score_ins > c["tau_ins"], 1, 0)

    # Repair logic: only react to detections that are significant
    repair_cond = detected & (pf > c["tau_rep"]) & (dynamic_imp > c["imp_threshold"])
    action = np.where(repair_cond, 2, action)

    return action, pf
