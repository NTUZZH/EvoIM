PARAMS = {
    # name: (value, low, high, scale)
    "risk_threshold":   (5.03e-09, 1e-09,  1e-06, "log"),
    "repair_threshold": (0.000244, 0.0001, 0.01,  "linear"),
    "imp_scale":        (3.13,     0.1,    20.0,  "linear"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    pf_next = assets["pf_next"]
    imp = assets["importance"]
    level = assets["level"]
    last_outcome = assets["last_outcome"]

    # Calculate expected risk growth
    risk_growth = (pf_next - pf) * imp

    # Unified inspection logic: check if risk growth exceeds threshold and is worth the cost
    is_risky = risk_growth > c["risk_threshold"]
    is_valuable = (imp * c["imp_scale"]) > assets["cost_inspect"]

    # Determine inspection action
    action = np.where((level < 2) & is_risky & is_valuable, 1, 0)

    # Repair logic: only if detected and pf exceeds a conservative threshold
    # This helps mitigate the "excessive repairs" seen in the feedback tail
    is_detected = (last_outcome == 1)
    is_high_pf = pf > c["repair_threshold"]

    repair_mask = (level < 2) & is_detected & is_high_pf
    action = np.where(repair_mask, 2, action)

    # Priority is the immediate risk to the turbine
    priority = pf + risk_growth

    return action, priority
