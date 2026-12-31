PARAMS = {
    # name: (value, low, high, scale)
    "tau_ins":      (0.00249, 1e-06, 0.5, "log"),
    "tau_rep_risk": (0.00338, 1e-06, 0.5, "log"),
    "tau_rep_det":  (0.0329,  1e-06, 0.5, "log"),
    "time_limit":   (25,      0,     30,  "int"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    importance = assets["importance"]
    detected = assets["last_outcome"] == 1

    # Determine actions based on failure probability and system importance
    # Added time_limit to inspection to reduce unnecessary late inspections
    action = np.where((pf > c["tau_ins"]) & (t < c["time_limit"]), INSPECT, NO_ACTION)

    # Repair if detected and pf is significant
    action = np.where(detected & (pf > c["tau_rep_det"]), REPAIR, action)

    # Proactive repair based on importance * pf (risk proxy)
    risk_score = importance * pf
    action = np.where(risk_score > c["tau_rep_risk"], REPAIR, action)

    return action, pf
