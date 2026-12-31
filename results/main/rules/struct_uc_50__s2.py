PARAMS = {
    # name: (value, low, high, scale)
    "num1":      (0.1,     0.01,  1.0,  "log"),
    "tau_ins":   (0.00226, 1e-06, 0.5,  "log"),
    "tau_rep":   (0.05,    1e-06, 0.5,  "log"),
    "imp_mult":  (6.49,    0.0,   10.0, "linear"),
    "min_steps": (4,       1,     30,   "int"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    importance = assets["importance"]
    detected = (assets["last_outcome"] == 1)
    steps_left = system["steps_left"]

    # Risk-weighted probability
    risk_score = pf * (1.0 + importance * c["imp_mult"])

    # Repair: Only if detected and high probability, or extremely high risk
    repair_mask = (detected & (pf > c["tau_rep"])) | (risk_score > c["num1"])

    # Inspection: Moderate risk and enough time left
    ins_mask = (risk_score > c["tau_ins"]) & (steps_left > c["min_steps"])

    # Priority logic
    action = np.where(repair_mask, 2, np.where(ins_mask, 1, 0))
    priority = risk_score

    return action, priority
