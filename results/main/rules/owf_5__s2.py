PARAMS = {
    # name: (value, low, high, scale)
    "tau_ins_l0":  (1.01e-07, 1e-07, 0.1,  "log"),
    "tau_ins_l1":  (1.28,     0.1,   10.0, "linear"),
    "tau_rep_min": (0.000235, 1e-06, 0.5,  "log"),
    "risk_mult":   (7.32,     0.1,   10.0, "linear"),
    "risk_sens":   (2.73,     1.0,   10.0, "linear"),
    "rep_limit":   (4,        1,     5,    "int"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    pf_next = assets["pf_next"]
    importance = assets["importance"]
    level = assets["level"]
    detected = assets["last_outcome"] == 1
    is_actionable = level != 2

    risk_score = (pf + pf_next) * importance * c["risk_mult"]
    ins_thresh = np.where(level == 0, c["tau_ins_l0"], c["tau_ins_l1"])

    repair_trigger = is_actionable & detected & (pf > c["tau_rep_min"])

    rep_count = np.sum(np.where(repair_trigger, 1, 0), axis=1, keepdims=True)
    is_rep_constrained = np.where(rep_count > c["rep_limit"], False, repair_trigger)

    action = np.where(is_rep_constrained, 2, 0)
    inspect_trigger = is_actionable & (action == 0) & (risk_score > ins_thresh)
    action = np.where(inspect_trigger, 1, action)

    priority = (pf + pf_next) * importance * c["risk_sens"]

    return action, priority
