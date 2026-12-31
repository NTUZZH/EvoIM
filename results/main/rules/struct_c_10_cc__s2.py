PARAMS = {
    # name: (value, low, high, scale)
    "tau_ins":        (0.000222, 0.0001, 0.5,  "log"),
    "tau_rep":        (0.0185,   0.01,   0.9,  "linear"),
    "imp_weight":     (20.8,     0.1,    50.0, "linear"),
    "min_imp":        (0.00647,  0.0,    1.0,  "linear"),
    "max_reps":       (0,        0,      5,    "int"),
    "min_steps_left": (4,        0,      30,   "int"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    importance = assets["importance"]
    detected = (assets["last_outcome"] == 1)

    # Risk-based score for choosing actions
    risk_score = pf * importance * c["imp_weight"]

    # Repair condition: detected and high probability of failure
    repair_mask = detected & (pf > c["tau_rep"])

    # Inspection condition: risk exceeds threshold and time remains
    inspect_mask = (risk_score > c["tau_ins"]) & \
                    (importance > c["min_imp"]) & \
                    (t < (system["horizon"] - c["min_steps_left"]))

    # Determine actions
    action = np.where(repair_mask, 2, 0)
    action = np.where(inspect_mask & (action == 0), 1, action)

    # Constraint to prevent multiple repairs in one step which causes high campaign/risk costs
    # Use top(score, 1) to pick only the most critical component to repair
    rep_score = pf * importance
    rep_score = np.where(repair_mask, rep_score, -1.0)
    is_top_repair = top(rep_score, c["max_reps"])

    # Final action selection
    action = np.where(repair_mask & is_top_repair, 2, action)

    return action, pf
