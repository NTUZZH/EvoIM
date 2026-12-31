PARAMS = {
    # name: (value, low, high, scale)
    "tau_ins":      (0.00164, 1e-06, 0.5,     "log"),
    "tau_rep_det":  (0.0349,  1e-06, 0.5,     "log"),
    "tau_rep_risk": (6.94,    0.1,   20.0,    "linear"),
    "risk_weight":  (9070.0,  100.0, 10000.0, "linear"),
    "repair_limit": (5,       1,     10,      "int"),
    "t_threshold":  (26,      0,     30,      "int"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    importance = assets["importance"]
    detected = assets["last_outcome"] == 1

    # Calculate a risk score that penalizes high probability of failure on critical components
    risk_score = importance * pf * c["risk_weight"]

    # Repair logic: Only repair if detected and pf is significant, OR if risk score is very high.
    # To avoid the "too many repairs" tail, we use a stricter risk threshold.
    rep_cond = (detected & (pf > c["tau_rep_det"])) | (risk_score > c["tau_rep_risk"])

    # Inspection logic: Inspect if pf is rising, but stop inspecting near the end of the horizon.
    ins_cond = (pf > c["tau_ins"]) & (t < c["t_threshold"])

    # Determine base actions
    action = np.where(rep_cond, 2, np.where(ins_cond, 1, 0))

    # Constraint: Limit the number of repairs per step to avoid excessive costs in the tail.
    # This addresses the "two or more components repaired in the same step" feedback.
    rep_mask = (action == 2)
    # Priority for repairs is the risk score
    rep_priority = risk_score
    top_repairs = top(rep_priority, c["repair_limit"], mask=rep_mask)

    # If a component is flagged for repair but isn't in the top N most critical, set to NO_ACTION
    action = np.where(rep_mask & ~top_repairs, 0, action)

    return action, pf
