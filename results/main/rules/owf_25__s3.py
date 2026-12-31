PARAMS = {
    # name: (value, low, high, scale)
    "tau_ins_0":  (1.02e-06, 1e-06, 0.5,  "log"),
    "tau_ins_1":  (0.219,    1e-06, 0.5,  "log"),
    "tau_rep":    (0.00903,  1e-06, 0.5,  "log"),
    "risk_mult":  (39.7,     0.1,   50.0, "linear"),
    "rep_mult":   (8.23,     0.1,   10.0, "linear"),
    "damp_const": (5.42,     1.0,   20.0, "linear"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    pf_next = assets["pf_next"]
    importance = assets["importance"]
    detected = assets["last_outcome"] == 1
    level = assets["level"]

    # Calculate a dynamic risk score
    risk_score = pf_next * importance * c["risk_mult"]

    # Dampen the score for components recently inspected to reduce excessive inspection costs
    time_factor = 1.0 - (assets["steps_since_inspection"] / c["damp_const"])
    risk_score = risk_score * np.maximum(0, time_factor)

    # Thresholds for inspection are specific to levels
    thresh_ins = np.where(level == 0, c["tau_ins_0"], c["tau_ins_1"])

    # Initial action: Inspect if risk score exceeds the threshold
    action = np.where(risk_score > thresh_ins, 1, 0)

    # Repair logic:
    # A repair is triggered if a detection occurred and the risk score is high.
    repair_cond = detected & (risk_score > c["tau_rep"] * c["rep_mult"])

    # Repair takes precedence over inspection
    action = np.where(repair_cond, 2, action)

    # Priority is the expected increase in risk, which the dispatcher uses to schedule
    priority = pf_next * importance

    return action, priority
