PARAMS = {
    # name: (value, low, high, scale)
    "tau_ins_l0": (1.05e-05, 1e-05,  0.1,    "log"),
    "tau_ins_l1": (0.442,    0.001,  0.5,    "log"),
    "tau_rep":    (0.000243, 0.0001, 0.1,    "log"),
    "num_crit":   (0.488,    0.01,   0.5,    "log"),
    "imp_weight": (55.1,     0.0,    100.0,  "linear"),
    "risk_scale": (3.39,     0.1,    1000.0, "log"),
    "rep_limit":  (1.77,     0.5,    5.0,    "linear"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    pf_next = assets["pf_next"]
    imp = assets["importance"]
    cost_i = assets["cost_inspect"]
    detected = (assets["last_outcome"] == 1)
    level = assets["level"]
    steps_since_repair = assets["steps_since_repair"]

    # Calculate risk-based scores
    risk_delta = (pf_next - pf) * imp * c["risk_scale"]
    ins_score = risk_delta / cost_i

    # Thresholds for inspection
    l0_thresh = c["tau_ins_l0"] / (1.0 + imp * c["imp_weight"])
    l1_thresh = c["tau_ins_l1"] / (1.0 + imp * c["imp_weight"])
    lvl_thresh = np.where(level == 0, l0_thresh, l1_thresh)

    # Initial action selection (Inspection)
    action = np.where(ins_score > lvl_thresh, 1, 0)

    # Repair logic: Triggered if detected and high probability, or critical probability
    # Simplified by removing the cost ratio and keeping the limit
    repair_trigger = (detected & (pf > c["tau_rep"])) | (pf > c["num_crit"])
    too_soon = (steps_since_repair < c["rep_limit"])

    # Override action to Repair if triggered and not too soon
    action = np.where(repair_trigger & ~too_soon, 2, action)

    # Enforce level constraints (Level 2 cannot be acted on)
    can_act = (level == 0) | (level == 1)
    action = np.where(can_act, action, 0)

    # Priority: Repairs are highest, then inspections, then based on failure probability
    priority = pf * imp
    priority = np.where(action == 2, priority + 1.0, priority)
    priority = np.where(action == 1, priority + 0.5, priority)

    return action, priority
