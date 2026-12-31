PARAMS = {
    # name: (value, low, high, scale)
    "tau_ins":       (1e-08,  1e-08, 0.1,  "log"),
    "tau_rep":       (0.128,  0.01,  1.0,  "log"),
    "imp_mult":      (7.02,   1.0,   20.0, "linear"),
    "t_start":       (2,      0,     20,   "int"),
    "decay":         (0.939,  0.9,   1.0,  "linear"),
    "lvl_1_penalty": (4.7,    1.0,   5.0,  "linear"),
    "time_weight":   (0.0823, 0.0,   0.2,  "linear"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    pf_next = assets["pf_next"]
    importance = assets["importance"]
    level = assets["level"]
    is_actionable = (level < 2)

    # Inspection strategy: Score based on risk and importance, tempered by time decay
    # Higher t makes inspection slightly more expensive/less frequent due to campaign costs
    adj_tau_ins = c["tau_ins"] * (t * c["decay"] + 1.0)
    ins_score = pf_next * importance * c["imp_mult"]
    ins_mask = (ins_score > adj_tau_ins) & is_actionable & (t > c["t_start"])

    # Repair strategy: Only repair if detection occurs AND the risk is significant
    # We weight the risk by the importance of the component and the level penalty
    detected = (assets["last_outcome"] == 1)
    base_risk = pf_next * importance * c["imp_mult"]

    # Level 1 components have a higher risk profile for failure
    effective_risk = np.where(level == 1, base_risk * c["lvl_1_penalty"], base_risk)

    # Time-dependent weight: Repair early if risk is high, but be conservative as t increases
    # to avoid the "too many repairs" tail observed in the feedback.
    time_factor = (1.0 - (t / system["horizon"]))
    rep_risk = effective_risk * time_factor * (1.0 + c["time_weight"] * t)

    # Repair mask requires detection and a high enough risk-to-cost ratio
    rep_mask = detected & (rep_risk > c["tau_rep"])

    # Final Action Logic
    # Priority 1: Repair (highest priority)
    # Priority 2: Inspection
    # Priority 3: No Action
    action = np.where(ins_mask, 1, 0)
    action = np.where(rep_mask, 2, action)

    # Ensure level 2 is never acted upon
    action = np.where(level == 2, 0, action)

    return action, pf
