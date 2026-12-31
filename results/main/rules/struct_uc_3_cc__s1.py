PARAMS = {
    # name: (value, low, high, scale)
    "interval":          (30,       1,      30,   "int"),
    "count":             (3,        1,      3,    "int"),
    "risk_threshold":    (0.000163, 0.0001, 0.1,  "log"),
    "rep_pf_thresh":     (0.0446,   0.001,  0.5,  "log"),
    "rep_imp_thresh":    (0.00385,  0.0001, 0.5,  "log"),
    "risk_mult":         (7.5,      1.0,    50.0, "linear"),
    "det_weight":        (0.112,    0.0,    0.5,  "linear"),
    "max_reps":          (1,        1,      3,    "int"),
    "rep_priority_mult": (4.36,     0.1,    10.0, "linear"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    pf_sys = system["pf_sys"]
    importance = assets["importance"]
    last_outcome = assets["last_outcome"]

    # Repair logic: detect-based or high-risk-importance-based
    detected = (last_outcome == 1)
    do_repair = (detected & (importance > c["det_weight"])) | \
                 ((pf > c["rep_pf_thresh"]) & (importance > c["rep_imp_thresh"]))

    # Score for repair prioritization: prioritize detections and high-risk components
    rep_priority = (detected * 2.0 + 1.0) * pf * importance * c["rep_priority_mult"]
    do_repair = do_repair & top(rep_priority, c["max_reps"])

    # Original inspection logic
    due = (t > 0) and ((t % c["interval"] == 0) | (pf_sys > c["risk_threshold"]))
    do_inspect = due & top(pf, c["count"])

    # Combine actions
    action = np.where(do_repair, 2, np.where(do_inspect, 1, 0))

    # Priority scaled by risk multiplier
    priority = pf * importance * c["risk_mult"]

    return action, priority
