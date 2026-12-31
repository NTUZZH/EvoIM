PARAMS = {
    # name: (value, low, high, scale)
    "num1":              (1.95,    0.5,   3.0,  "log"),
    "repair_threshold":  (0.549,   0.1,   0.8,  "linear"),
    "inspect_score":     (2.9e-07, 1e-07, 1.0,  "log"),
    "risk_weight":       (0.0205,  0.0,   10.0, "linear"),
    "time_decay":        (0.321,   0.0,   1.0,  "linear"),
    "level_0_mult":      (27.6,    1.0,   30.0, "linear"),
    "level_1_mult":      (0.168,   0.1,   2.0,  "linear"),
    "min_repair_steps":  (3,       1,     10,   "int"),
    "max_repairs_limit": (14,      1,     20,   "int"),
    "tail_cutoff":       (18,      10,    20,   "int"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    pf_next = assets["pf_next"]
    imp = assets["importance"]
    lvl = assets["level"]

    rep_count = memory.get("rep_count", 0)
    l_mult = np.where(lvl == 0, c["level_0_mult"], c["level_1_mult"])

    time_factor = 1.0 - (t / system["horizon"])
    score = pf_next * imp * (1.0 + c["risk_weight"] * time_factor)
    score = score * (c["time_decay"] ** (assets["steps_since_inspection"] * c["num1"])) * l_mult

    is_detected = assets["last_outcome"] == 1
    is_critical = pf > c["repair_threshold"]
    is_ready = assets["steps_since_repair"] >= c["min_repair_steps"]
    under_limit = rep_count < c["max_repairs_limit"]
    not_in_tail = t < c["tail_cutoff"]

    repair_req = np.where((is_detected | is_critical) & is_ready & under_limit & not_in_tail, 2, 0)
    insp_req = np.where((score > c["inspect_score"]) & (repair_req == 0), 1, 0)

    action = np.where(repair_req == 2, 2, insp_req)
    action = np.where(lvl == 2, 0, action)

    return action, pf
