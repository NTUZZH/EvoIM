PARAMS = {
    # name: (value, low, high, scale)
    "risk_threshold": (4.57e-05, 1e-05, 0.1,   "log"),
    "lvl_mult":       (12.9,     1.0,   100.0, "log"),
    "risk_scale":     (0.333,    0.1,   10.0,  "log"),
    "horizon_factor": (0.221,    0.0,   1.0,   "linear"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    pf_next = assets["pf_next"]
    importance = assets["importance"]
    last_outcome = assets["last_outcome"]
    level = assets["level"]

    # Risk calculation
    risk_score = (pf_next - pf) * importance * c["risk_scale"]

    # Threshold calculation
    threshold_ins = np.where(level == 0, c["risk_threshold"], c["risk_threshold"] * c["lvl_mult"])

    # Action logic: Repair on detection, Inspect on high risk if time allows
    # Level 2 (index 2) is ignored by the logic since level is only 0 or 1 for actionable items
    action = np.where(last_outcome == 1, 2, 0)

    time_rem = (system["horizon"] - t) / system["horizon"]
    to_inspect = (risk_score > threshold_ins) & (last_outcome != 1) & (time_rem > c["horizon_factor"])

    action = np.where(to_inspect & (action == 0), 1, action)

    # Enforce level 2 constraint
    action = np.where(level > 1, 0, action)

    priority = risk_score

    return action, priority
