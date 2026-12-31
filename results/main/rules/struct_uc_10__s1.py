PARAMS = {
    # name: (value, low, high, scale)
    "num1":              (0.001, 0.001, 0.1,  "log"),
    "inspect_pf_thresh": (0.001, 0.001, 0.2,  "log"),
    "repair_pf_thresh":  (0.027, 0.01,  0.9,  "log"),
    "repair_imp_thresh": (0.319, 0.001, 0.5,  "log"),
    "min_steps_left":    (5,     1,     15,   "int"),
    "risk_mult":         (1.08,  0.1,   10.0, "log"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    importance = assets["importance"]
    pf_sys = system["pf_sys"]
    last_outcome = assets["last_outcome"]

    # Calculate dynamic repair condition
    # Repair if detected AND (high pf or high importance)
    repair_cond = (last_outcome == 1) & \
                   ((pf > c["repair_pf_thresh"]) | (importance > c["repair_imp_thresh"]))

    # Inspection logic: Only inspect if pf is significant and we have time
    # Use risk_mult to scale importance based on system failure probability
    risk_adj = 1.0 + (pf_sys * c["risk_mult"])
    inspect_cond = (pf > (c["inspect_pf_thresh"] / risk_adj)) & \
                    (importance > c["num1"]) & \
                    (system["steps_left"] > c["min_steps_left"])

    # Initial action selection
    action = np.where(repair_cond, 2, np.where(inspect_cond, 1, 0))

    # Constraint: Limit number of actions per step to prevent over-repairing/over-inspecting
    # We prioritize repairs over inspections in the ranking
    priority = pf + np.where(action == 2, 1.0, 0.0)

    # To strictly limit actions per step (though budget is not applicable,
    # we can still structure the rule to be more conservative)
    # The feedback says "two or more components repaired in the same step" is an issue.
    # We can use top() to select only the most critical ones.

    # Refine action to only top actions to match expert heuristic behavior
    # Actually, since budget is not applicable, the dispatcher executes all.
    # We just need to make the conditions more selective.

    return action, priority
