PARAMS = {
    # name: (value, low, high, scale)
    "tau_ins_l0":       (2.93e-08, 1e-08,  1.0,  "log"),
    "tau_ins_l1":       (0.442,    0.001,  0.5,  "log"),
    "tau_rep_l0":       (0.0005,   0.0001, 0.5,  "log"),
    "tau_rep_l1":       (0.000119, 0.0001, 0.5,  "log"),
    "risk_weight":      (0.123,    0.1,    10.0, "linear"),
    "min_repair_steps": (1,        1,      10,   "int"),
    "level_penalty":    (0.243,    0.1,    1.0,  "linear"),
    "time_bias":        (1.25,     0.1,    5.0,  "linear"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    pf_next = assets["pf_next"]
    importance = assets["importance"]
    level = assets["level"]
    last_outcome = assets["last_outcome"]
    steps_since_repair = assets["steps_since_repair"]

    # Score balancing risk, level cost, and time pressure
    base_score = pf_next * importance * c["risk_weight"]
    penalty = np.where(level == 1, c["level_penalty"], 1.0)
    score = base_score * penalty * (1.0 + t / c["time_bias"])

    # Inspection thresholds
    tau_ins = np.where(level == 0, c["tau_ins_l0"], c["tau_ins_l1"])
    inspect_cond = score > tau_ins

    # Repair logic
    tau_rep = np.where(level == 0, c["tau_rep_l0"], c["tau_rep_l1"])
    repair_cond = (last_outcome == 1) & (pf > tau_rep) & (steps_since_repair > c["min_repair_steps"])

    # Action selection
    action = np.where(repair_cond, 2, np.where(inspect_cond, 1, 0))
    action = np.where(level > 1, 0, action)

    return action, pf
