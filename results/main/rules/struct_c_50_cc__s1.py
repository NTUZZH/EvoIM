PARAMS = {
    # name: (value, low, high, scale)
    "pf_rep_threshold": (0.0605,  0.01,  0.2, "linear"),
    "pf_ins_threshold": (0.00103, 0.001, 0.1, "linear"),
    "imp_min":          (0.0015,  0.0,   0.5, "linear"),
    "rep_priority":     (0.142,   0.1,   5.0, "linear"),
    "time_limit":       (27,      0,     30,  "int"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    pf_next = assets["pf_next"]
    importance = assets["importance"]
    last_outcome = assets["last_outcome"]
    cf = system["common_factor"]

    # Repair logic: focus on high probability of failure and high importance
    # Reduced the reliance on the common factor to avoid excessive repairs
    is_high_risk = pf_next > c["pf_rep_threshold"]
    is_critical = importance > c["imp_min"]

    # Repair if high risk/importance or if we have a clear detection
    rep_cond = (is_high_risk & is_critical) | ((last_outcome == 1) & is_high_risk)

    # Inspection logic: targeted at components with rising risk but below repair threshold
    ins_cond = (pf_next > c["pf_ins_threshold"]) & \
                (importance > c["imp_min"]) & \
                (t < c["time_limit"]) & \
                (pf_next < c["pf_rep_threshold"])

    # Determine actions
    action = np.where(rep_cond, 2, 0)
    action = np.where((ins_cond) & (action == 0), 1, action)

    # Priority is based on the risk of the component
    priority = pf_next * importance
    priority = np.where(action == 2, priority * c["rep_priority"], priority)

    return action, priority
