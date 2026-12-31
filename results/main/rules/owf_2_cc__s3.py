PARAMS = {
    # name: (value, low, high, scale)
    "num1":         (4,     1,     20,  "int"),
    "interval":     (3,     2,     10,  "int"),
    "pf_threshold": (0.001, 0.001, 0.5, "log"),
    "risk_mult":    (4.0,   0.5,   5.0, "linear"),
    "repair_imp":   (0.601, 0.1,   1.0, "linear"),
    "level1_limit": (0.119, 0.01,  0.2, "linear"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    importance = assets["importance"]
    is_window = (t % c["interval"] == 0)
    score = pf * importance * c["risk_mult"]

    action = np.where(is_window & (score > c["pf_threshold"]), 1, 0)
    action = np.where(t > c["num1"], 1, action)

    detected = (assets["last_outcome"] == 1).astype(np.int32)
    repair_cond = (detected == 1) & (pf > c["pf_threshold"]) & (importance > c["repair_imp"])
    action = np.where(repair_cond, 2, action)

    # Restrict level 1 inspections to high pf to reduce campaign costs
    is_level_1 = (assets["level"] == 1).astype(np.int32)
    action = np.where(is_level_1 & (action == 1) & (pf < c["level1_limit"]), 0, action)

    action = np.where(assets["level"] == 2, 0, action)

    return action, pf
