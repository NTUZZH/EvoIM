PARAMS = {
    # name: (value, low, high, scale)
    "tau_ins":   (0.00585, 0.0001, 0.5,   "log"),
    "tau_rep":   (0.00208, 0.0001, 0.5,   "log"),
    "risk_mult": (98.1,    0.1,    100.0, "log"),
    "w_level":   (0.973,   0.0,    1.0,   "linear"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    pf_next = assets["pf_next"]
    importance = assets["importance"]
    level = assets["level"]
    detected = (assets["last_outcome"] == 1).astype(np.int32)

    # Unified risk score calculation
    risk_score = importance * pf_next * c["risk_mult"]

    # Adjust score by level and time
    # time_factor handles the horizon to avoid unnecessary actions at the very end
    time_factor = 1.0 - (t / system["horizon"])
    adj_score = risk_score * time_factor * (1.0 - level * c["w_level"])

    # Decision logic:
    # 1. Repair if detected and score is above repair threshold
    # 2. Inspect if score is above inspection threshold
    # 3. No action otherwise
    # Level 2 is explicitly masked to 0

    action = np.where(adj_score > c["tau_ins"], 1, 0)
    action = np.where(detected & (adj_score > c["tau_rep"]), 2, action)
    action = np.where(level == 2, 0, action)

    # Priority is the current failure probability scaled by importance
    priority = pf * importance

    return action, priority
