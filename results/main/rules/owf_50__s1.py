PARAMS = {
    # name: (value, low, high, scale)
    "risk_weight":      (0.0122,   0.01,   1.0,  "linear"),
    "ins_threshold":    (1.03e-06, 1e-06,  0.5,  "log"),
    "rep_threshold":    (0.000244, 0.0001, 0.1,  "log"),
    "time_penalty":     (1.08,     1.0,    20.0, "linear"),
    "importance_scale": (0.672,    0.05,   1.0,  "linear"),
    "level_penalty":    (4.34,     1.0,    5.0,  "linear"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    pf_next = assets["pf_next"]
    importance = assets["importance"]
    cost_ins = assets["cost_inspect"]
    cost_rep = assets["cost_repair"]
    last_outcome = assets["last_outcome"]
    steps_since_ins = assets["steps_since_inspection"]
    level = assets["level"]

    risk_increase = importance * (pf_next - pf)

    # Scale the inspection score by cost_ins to penalize expensive level 1 inspections
    ins_score = risk_increase / (cost_ins * (1.0 + (steps_since_ins * c["time_penalty"]) * (1.0 - level * c["level_penalty"])))

    # Increased threshold and normalized by cost to reduce over-inspection
    action = np.where(ins_score > (c["ins_threshold"] * c["risk_weight"] * importance * cost_ins), 1, 0)

    rep_cond = (last_outcome == 1) & (pf > c["rep_threshold"]) & (importance > c["importance_scale"])
    repair_action = np.where(rep_cond, 2, 0)

    final_action = np.where(repair_action == 2, 2, action)
    priority = pf * importance

    return final_action, priority
