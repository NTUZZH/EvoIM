PARAMS = {
    # name: (value, low, high, scale)
    "tau_rep":    (0.000702, 1e-06, 0.5,    "log"),
    "tau_ins":    (1e-06,    1e-06, 0.5,    "log"),
    "imp_mult":   (964.0,    1.0,   1000.0, "log"),
    "l1_penalty": (498.0,    0.0,   500.0,  "linear"),
    "start_t":    (3,        0,     20,     "int"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    importance = assets["importance"]
    detected = (assets["last_outcome"] == 1).astype(np.float64)
    is_l1 = (assets["level"] == 1).astype(np.float64)
    can_repair = (assets["level"] < 2).astype(np.float64)

    # Repair logic: Higher threshold for level 1 to avoid campaign costs
    rep_thresh = c["tau_rep"] + (is_l1 * c["l1_penalty"])
    repair_req = (detected > 0) & (pf > rep_thresh) & (can_repair > 0)
    action = np.where(repair_req, 2, 0)

    # Inspection logic: Significantly higher penalty for level 1 to reduce campaign occurrences
    risk_score = pf * importance * c["imp_mult"]
    insp_thresh = c["tau_ins"] + (is_l1 * c["l1_penalty"])

    # Only inspect if not repairing and risk exceeds threshold, starting later to save costs
    insp_req = (action == 0) & (risk_score > insp_thresh) & (t >= c["start_t"])
    action = np.where(insp_req, 1, action)

    return action, pf
