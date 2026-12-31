PARAMS = {
    # name: (value, low, high, scale)
    "risk_weight":     (18.9,     1.0,   500.0, "linear"),
    "ins_thresh_0":    (0.0013,   1e-06, 0.5,   "log"),
    "ins_thresh_1":    (0.0478,   1e-06, 0.5,   "log"),
    "rep_thresh_det":  (0.000833, 1e-06, 0.5,   "log"),
    "rep_thresh_risk": (0.402,    1e-06, 0.5,   "log"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    pf_next = assets["pf_next"]
    importance = assets["importance"]
    detected = (assets["last_outcome"] == 1)
    level_mask = (assets["level"] < 2)

    # Risk calculation weighted by importance and time remaining
    # Higher risk_weight helps prioritize high-impact components
    time_factor = (system["steps_left"] / system["horizon"])
    risk_score = pf_next * importance * c["risk_weight"] * time_factor

    # Thresholds for inspection based on level
    thresh_ins = np.where(assets["level"] == 1, c["ins_thresh_1"], c["ins_thresh_0"])

    # Repair logic: Only repair if detection is positive and risk is significant,
    # or if risk score is extremely high.
    # Added a check to avoid "panic repairs" on low-importance components.
    rep_cond = (detected & (pf > c["rep_thresh_det"])) | (risk_score > c["rep_thresh_risk"])

    # Action assignment
    action = np.where(rep_cond, 2, 0)

    # Inspection logic: Inspect if risk is above threshold and no repair is planned
    action = np.where((risk_score > thresh_ins) & (action == 0), 1, action)

    # Constraint: Only level 0 and 1 can be acted upon
    action = np.where(level_mask, action, 0)

    return action, pf
