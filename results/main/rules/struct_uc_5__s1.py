PARAMS = {
    # name: (value, low, high, scale)
    "tau_ins":      (0.00104, 1e-06, 1.0,  "log"),
    "tau_rep_det":  (0.0562,  1e-06, 1.0,  "log"),
    "tau_rep_high": (0.309,   0.0,   1.0,  "linear"),
    "imp_weight":   (6.93,    0.0,   10.0, "linear"),
    "max_ins":      (2,       1,     5,    "int"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    importance = assets["importance"]
    detected = assets["last_outcome"] == 1
    pf_sys = system["pf_sys"]
    steps_left = system["steps_left"]
    horizon = system["horizon"]
    n = system["n"]

    # Simplified inspection score without complex memory
    score_ins = pf * (1.0 + c["imp_weight"] * importance) * (steps_left / horizon)

    # Initial action selection
    action = np.where(score_ins > c["tau_ins"], 1, 0)

    # Budgeting: Limit to max_ins per step
    mask = (action == 1)
    action = np.where(top(score_ins, c["max_ins"], mask=mask), 1, 0)

    # Repair logic:
    # 1. Repair if detected and pf is significant
    # 2. Repair if pf is very high (high risk)
    # 3. Repair if system is already failing (pf_sys > 0.5)
    repair_cond = (detected & (pf > c["tau_rep_det"])) | \
                   (pf > c["tau_rep_high"]) | \
                   (pf_sys > 0.5)

    action = np.where(repair_cond, 2, action)

    return action, pf
