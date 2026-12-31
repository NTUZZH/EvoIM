PARAMS = {
    # name: (value, low, high, scale)
    "num1":      (0.000109, 0.0001, 0.01, "log"),
    "num2":      (24,       1,      60,   "int"),
    "num3":      (0.0157,   0.002,  0.2,  "log"),
    "tau_ins":   (0.00478,  1e-06,  0.5,  "log"),
    "tau_rep":   (0.475,    1e-06,  0.5,  "log"),
    "pf_rep":    (0.24,     0.01,   0.9,  "linear"),
    "imp_rep":   (0.000156, 1e-05,  1.0,  "log"),
    "risk_mult": (13.9,     0.1,    50.0, "linear"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    pf_next = assets["pf_next"]
    importance = assets["importance"]
    detected = assets["last_outcome"] == 1
    steps_left = system["steps_left"]
    horizon = system["horizon"]

    # Risk score weighted by remaining time
    risk_score = importance * pf_next * c["risk_mult"] * (steps_left / horizon)

    # Tightened repair logic to avoid excessive repairs (over-repairing issue)
    # Use higher pf_rep and higher imp_rep to filter out low-impact components
    repair_cond = (detected & (risk_score > c["tau_rep"])) | \
                   ((pf_next > c["pf_rep"]) & (importance > c["imp_rep"]))

    # Ensure we only repair if there is significant risk or a very high failure probability
    repair_cond = repair_cond & (pf_next > c["num1"])

    # Inspection logic
    ins_cond = (pf > c["tau_ins"]) & (importance > c["imp_rep"] * 0.5)
    ins_cond = np.where(t > c["num2"], ins_cond & (pf > c["num3"]), ins_cond)

    # Actions
    action = np.full(pf.shape, 0)
    action = np.where(repair_cond, 2, action)
    action = np.where(ins_cond & (action == 0), 1, action)

    # Priority: prioritize components with highest risk contribution
    priority = pf_next * importance

    return action, priority
