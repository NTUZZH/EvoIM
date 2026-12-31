PARAMS = {
    # name: (value, low, high, scale)
    "tau_ins_l0": (1.35e-09, 1e-09, 0.1,  "log"),
    "tau_ins_l1": (0.492,    1e-06, 0.5,  "log"),
    "tau_rep_l0": (0.000514, 1e-06, 0.5,  "log"),
    "tau_rep_l1": (0.00724,  1e-06, 0.5,  "linear"),
    "risk_mult":  (4.49,     0.1,   20.0, "linear"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    importance = assets["importance"]
    level = assets["level"]
    detected = (assets["last_outcome"] == 1)

    risk_score = pf * importance * c["risk_mult"]
    thresh_ins = np.where(level == 1, c["tau_ins_l1"], c["tau_ins_l0"])
    thresh_rep = np.where(level == 1, c["tau_rep_l1"], c["tau_rep_l0"])

    # Action logic: Repair if detected and pf > threshold, else Inspect if risk > threshold
    action = np.where(detected & (pf > thresh_rep), 2, 0)
    action = np.where((action == 0) & (level < 2) & (risk_score > thresh_ins), 1, action)

    priority = np.where(action == 2, 1.0, risk_score)
    return action, priority
