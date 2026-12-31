PARAMS = {
    # name: (value, low, high, scale)
    "tau_ins":    (0.00457, 0.0001, 0.5,  "log"),
    "tau_rep":    (0.0318,  0.0001, 0.5,  "log"),
    "risk_mult":  (1.01,    0.0,    10.0, "linear"),
    "time_decay": (0.905,   0.9,    1.0,  "linear"),
    "max_rep":    (4,       1,      5,    "int"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    importance = assets["importance"]
    detected = (assets["last_outcome"] == 1).astype(np.int32)

    # Decision scores
    # Inspection is triggered by high importance and high pf, decayed by time
    ins_score = (pf + importance * c["risk_mult"]) * (c["time_decay"] ** t)
    action = np.where(ins_score > c["tau_ins"], 1, 0)

    # Repair is triggered by a detection and a threshold on pf
    is_repair = (detected == 1) & (pf > c["tau_rep"])

    # Use top to limit repairs per step to avoid high campaign costs and excessive risk
    # Priority for repair is pf * importance
    rep_priority = pf * importance
    top_rep_mask = top(rep_priority, c["max_rep"], mask=is_repair)

    # Final action assignment
    action = np.where(is_repair, 2, action)
    action = np.where(is_repair & ~top_rep_mask, 0, action)

    # Priority for dispatcher (highest pf * importance first)
    priority = pf * importance

    return action, priority
