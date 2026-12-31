PARAMS = {
    # name: (value, low, high, scale)
    "tau_ins":     (0.0747,   0.001, 0.5, "log"),
    "tau_rep":     (0.000233, 1e-05, 0.5, "log"),
    "min_gap_ins": (5,        1,     20,  "int"),
    "top_k":       (1,        1,     2,   "int"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    last_outcome = assets["last_outcome"]
    steps_since_ins = assets["steps_since_inspection"]
    steps_since_rep = assets["steps_since_repair"]
    imp = assets["importance"]

    # Inspection logic: trigger based on probability, gap, and importance
    ins_cond = (pf > c["tau_ins"]) & \
               (steps_since_ins >= c["min_gap_ins"])

    # Score for top_k to ensure we prioritize the most critical components
    score = ins_cond * pf * imp
    action = np.where(top(score, c["top_k"]), 1, 0)

    # Repair logic: only repair if detected and probability exceeds threshold
    detected = (last_outcome == 1)
    rep_cond = detected & (pf > c["tau_rep"])

    # Override to repair if condition met
    action = np.where(rep_cond, 2, action)

    return action, pf
