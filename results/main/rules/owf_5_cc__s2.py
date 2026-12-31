PARAMS = {
    # name: (value, low, high, scale)
    "tau_ins":      (0.0132, 0.001,  1.0,   "log"),
    "tau_rep":      (0.151,  0.0001, 0.5,   "log"),
    "imp_weight":   (307.0,  1.0,    500.0, "linear"),
    "time_decay":   (0.379,  0.0,    1.0,   "linear"),
    "lv1_penalty":  (1.15,   1.0,    5.0,   "linear"),
    "max_ins_freq": (2.29,   1.0,    10.0,  "linear"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    importance = assets["importance"]
    detected = assets["last_outcome"] == 1
    level = assets["level"]

    risk_score = pf * importance * c["imp_weight"]
    adj_tau_ins = c["tau_ins"] * (1.0 - t * c["time_decay"])
    adj_tau_ins = np.where(level == 1, adj_tau_ins * c["lv1_penalty"], adj_tau_ins)

    # Simplified logic: Inspect based on risk and frequency, Repair on detection and risk
    do_inspect = (risk_score > adj_tau_ins) & (assets["steps_since_inspection"] < c["max_ins_freq"])

    is_repairable = level < 2
    do_repair = detected & is_repairable & (risk_score > c["tau_rep"])

    action = np.where(do_repair, 2, np.where(do_inspect, 1, 0))
    priority = pf * importance

    return action, priority
