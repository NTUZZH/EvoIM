PARAMS = {
    # name: (value, low, high, scale)
    "num1":      (3,        1,      10,   "int"),
    "ins_th_0":  (1.05e-05, 1e-06,  0.1,  "log"),
    "ins_th_1":  (0.00174,  0.0001, 0.1,  "log"),
    "rep_th":    (0.0119,   0.001,  0.5,  "log"),
    "risk_mult": (20.9,     0.1,    50.0, "linear"),
    "max_rep_t": (19,       1,      19,   "int"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    pf_next = assets["pf_next"]
    imp = assets["importance"]
    level = assets["level"]
    last_outcome = assets["last_outcome"]

    # Thresholds scaled by level and time remaining to avoid late repairs
    steps_left = system["steps_left"]
    time_factor = steps_left / system["horizon"]

    ins_threshold = np.where(level == 0, c["ins_th_0"], c["ins_th_1"])
    ins_threshold = ins_threshold * (1.0 + time_factor)

    # Risk calculation for repairs
    risk_score = pf * imp * c["risk_mult"]

    # Repair logic: Only if detected, risk is high, level is actionable, and enough time remains
    do_repair = (last_outcome == 1) & \
                 (risk_score > c["rep_th"]) & \
                 (level < 2) & \
                 (t < c["max_rep_t"])

    # Inspection logic: If not repairing, inspect if pf exceeds threshold and time is sufficient
    do_inspect = (pf > ins_threshold) & \
                  (level < 2) & \
                  (~do_repair) & \
                  (t < (system["horizon"] - c["num1"]))

    # Action construction
    action = np.zeros(pf.shape, dtype=np.int32)
    action = np.where(do_repair, 2, action)
    action = np.where(do_inspect, 1, action)

    # Priority: use expected risk increase weighted by importance
    priority = (pf_next - pf) * imp

    return action, priority
