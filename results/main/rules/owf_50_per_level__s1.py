PARAMS = {
    # name: (value, low, high, scale)
    "num1":            (17,      1,     30,   "int"),
    "risk_threshold":  (0.00486, 1e-05, 0.5,  "log"),
    "level_0_weight":  (19.2,    0.1,   20.0, "log"),
    "level_1_weight":  (0.487,   0.05,  5.0,  "log"),
    "repair_priority": (10.6,    9.0,   11.0, "linear"),
    "early_insp_mult": (4.93,    1.0,   5.0,  "linear"),
    "late_penalty":    (0.955,   0.1,   1.0,  "linear"),
    "risk_mult":       (0.954,   0.1,   1.0,  "linear"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    pf_next = assets["pf_next"]
    importance = assets["importance"]
    level = assets["level"]
    last_outcome = assets["last_outcome"]

    weight = np.where(level == 0, c["level_0_weight"], c["level_1_weight"])

    # Risk score adjusted by time decay to prioritize earlier actions and reduce total risk cost
    time_factor = (1 - (t / system["horizon"])) ** c["late_penalty"]
    weighted_risk = pf_next * importance * weight * c["risk_mult"] * time_factor

    # Sensitivity to risk thresholds and early time steps
    time_factor_insp = np.where(t < c["num1"], c["early_insp_mult"], 1.0)
    effective_risk = weighted_risk * time_factor_insp

    repair_mask = (last_outcome == 1) | (weighted_risk > c["risk_threshold"])
    inspect_mask = (effective_risk > c["risk_threshold"]) & (level < 2)

    actions = np.full(pf.shape, 0)
    actions = np.where(repair_mask & (level < 2), 2, actions)
    actions = np.where((actions == 0) & inspect_mask, 1, actions)

    priority = weighted_risk + (pf * importance)
    priority = np.where(actions == 2, priority * c["repair_priority"], priority)
    priority = np.where(actions == 1, priority * 0.5, priority)

    return actions, priority
