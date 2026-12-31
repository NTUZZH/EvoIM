PARAMS = {
    # name: (value, low, high, scale)
    "tau_rep_det":    (0.0488,  0.01,   0.5,  "log"),
    "tau_rep_no_det": (0.0305,  0.01,   0.5,  "log"),
    "tau_ins":        (0.00011, 0.0001, 0.1,  "log"),
    "imp_weight":     (14.0,    1.0,    50.0, "log"),
    "pf_next_min":    (0.00123, 0.001,  0.1,  "log"),
    "time_scale":     (0.0358,  0.0,    0.1,  "linear"),
    "rep_imp_thresh": (0.0519,  0.0,    1.0,  "linear"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    pf_next = assets["pf_next"]
    importance = assets["importance"]
    detected = assets["last_outcome"] == 1

    # Repair logic: Detect if high pf and either detected or high importance
    # Reduced tau_rep_no_det to avoid over-repairing low-risk components
    rep_det = detected & (pf > c["tau_rep_det"])
    rep_no_det = (~detected) & (pf > c["tau_rep_no_det"]) & (importance > c["rep_imp_thresh"])
    action_repair = np.where(rep_det | rep_no_det, 2, 0)

    # Inspection logic: prioritize components with high importance and rising pf_next
    # Use a linear time decay to reduce inspections as the horizon closes
    time_factor = 1.0 - (t * c["time_scale"])
    # Score combines importance and expected growth
    ins_score = importance * pf_next * c["imp_weight"] * time_factor

    # Stricter conditions to reduce the number of inspections (currently too high)
    ins_cond = (action_repair == 0) & \
                (ins_score > c["tau_ins"]) & \
                (pf_next > c["pf_next_min"])

    action_inspect = np.where(ins_cond, 1, 0)

    # Final selection: Repair overrides inspection
    action = np.where(action_repair == 2, 2, action_inspect)

    # Priority is the risk contribution
    priority = pf * importance

    return action, priority
