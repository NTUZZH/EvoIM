PARAMS = {
    # name: (value, low, high, scale)
    "ins_threshold": (0.0054,   0.0001, 0.1,  "log"),
    "rep_threshold": (0.000481, 0.0001, 0.1,  "log"),
    "risk_mult":     (5.56,     1.0,    20.0, "linear"),
    "cost_adj":      (3.77,     0.5,    5.0,  "linear"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    pf_next = assets["pf_next"]
    imp = assets["importance"]
    last_outcome = assets["last_outcome"]
    level = assets["level"]
    steps_left = system["steps_left"]

    # Calculate risk increase scaled by importance
    risk_inc = (pf_next - pf) * imp * c["risk_mult"]

    # Inspection score adjusted for level cost and time remaining
    ins_score = (risk_inc * steps_left) / (assets["cost_inspect"] * (1.0 + level * c["cost_adj"]))

    # Repair condition: Detection occurred and failure probability is above threshold
    repair_cond = (last_outcome == 1) & (pf > c["rep_threshold"]) & (level != 2)

    # Inspection condition: Score exceeds threshold and no repair is being performed
    inspect_cond = (level != 2) & (ins_score > c["ins_threshold"]) & (~repair_cond)

    # Determine actions
    action = np.where(repair_cond, 2, np.where(inspect_cond, 1, 0))

    # Priority is the immediate risk increase
    priority = risk_inc

    return action, priority
