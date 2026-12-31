PARAMS = {
    # name: (value, low, high, scale)
    "num1":                (0.01,    0.01,  1.0, "log"),
    "num2":                (10,      1,     30,  "int"),
    "num3":                (4.0,     0.04,  4.0, "log"),
    "risk_threshold":      (0.00015, 1e-05, 0.1, "log"),
    "repair_pf_threshold": (0.08,    0.01,  0.9, "linear"),
    "max_repairs":         (3,       1,     5,   "int"),
    "inspection_freq":     (6,       2,     12,  "int"),
    "min_pf_for_action":   (0.05,    0.001, 0.5, "log"),
    "importance_weight":   (1.5,     0.1,   5.0, "linear"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    importance = assets["importance"]
    p_detect = assets["p_detect"]
    last_outcome = assets["last_outcome"]
    pf_sys = system["pf_sys"]

    # Score based on expected risk and importance
    risk_score = importance * (pf + p_detect) * c["importance_weight"]

    # Condition for any action: system risk or individual component failure probability
    active_mask = (pf_sys > c["risk_threshold"]) | (pf > c["min_pf_for_action"])

    # Repair logic: Only if detected AND pf is high enough to justify cost
    # Use importance to prioritize which ones to repair if multiple are detected
    do_repair = (last_outcome == 1) & (pf > c["repair_pf_threshold"])

    # Inspection logic: Periodic check for high-importance components or high system risk
    due = (t % c["inspection_freq"] == 0)
    do_inspect = due & (importance > c["num1"]) & active_mask
    # Also inspect if risk is very high regardless of schedule
    do_inspect = np.where(risk_score > c["risk_threshold"] * c["num2"], do_inspect | active_mask, do_inspect)

    action = np.zeros(pf.shape, dtype=int)
    action = np.where(do_repair, 2, action)
    action = np.where((action == 0) & do_inspect, 1, action)

    # Priority for repairs to respect max_repairs and minimize risk cost spikes
    # Priority is high for high pf and high importance
    repair_priority = pf * importance
    is_top_repair = top(repair_priority, c["max_repairs"], mask=(action == 2))
    action = np.where((action == 2) & (~is_top_repair), 0, action)

    # Final check: if a component is extremely risky and not being handled, inspect it
    extreme_risk = (pf > c["num3"]) & (action == 0)
    action = np.where(extreme_risk, 1, action)

    return action, pf
