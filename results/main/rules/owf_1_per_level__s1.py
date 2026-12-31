PARAMS = {
    # name: (value, low, high, scale)
    "ins_thresh_l0":  (2.47e-05, 1e-05,  0.01, "linear"),
    "ins_thresh_l1":  (0.00418,  0.0001, 0.05, "linear"),
    "rep_thresh_l0":  (0.0487,   0.0001, 0.05, "linear"),
    "rep_thresh_l1":  (0.0482,   0.0001, 0.05, "linear"),
    "min_steps_left": (4,        1,      10,   "int"),
    "risk_mult":      (2.47,     0.1,    20.0, "linear"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    level = assets["level"]
    detected = (assets["last_outcome"] == 1)
    steps_left = system["steps_left"]
    is_actionable = (level < 2)

    # Threshold selection
    t_ins = np.where(level == 0, c["ins_thresh_l0"], c["ins_thresh_l1"])
    t_rep = np.where(level == 0, c["rep_thresh_l0"], c["rep_thresh_l1"])

    # Repair: Detection-based or high risk/probability
    # importance * pf * risk_mult helps prioritize components that contribute most to risk cost
    risk_score = pf * assets["importance"] * c["risk_mult"]
    rep_req = (detected | (risk_score > t_rep)) & (steps_left >= c["min_steps_left"]) & is_actionable

    # Inspect: Trigger if probability is high and not repairing
    ins_req = (pf > t_ins) & (~rep_req) & (steps_left >= c["min_steps_left"]) & is_actionable

    # Action assignment
    action = np.zeros(pf.shape, dtype=np.int32)
    action = np.where(rep_req, 2, action)
    action = np.where(ins_req, 1, action)

    return action, pf
