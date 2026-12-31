PARAMS = {
    # name: (value, low, high, scale)
    "num1":       (47,      1,      150,  "int"),
    "tau_ins":    (0.00955, 0.0001, 0.5,  "log"),
    "tau_rep":    (0.0757,  0.0001, 0.5,  "log"),
    "imp_weight": (0.15,    0.0,    10.0, "linear"),
    "time_limit": (26,      0,      30,   "int"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    importance = assets["importance"]
    detected = (assets["last_outcome"] == 1)

    # Calculate a risk score combining failure probability and system importance
    risk_score = pf * (1.0 + importance * c["imp_weight"])

    # Repair: If detected and pf is above the repair threshold
    # This handles the high-risk failures detected in the tail.
    repair_mask = detected & (pf > c["tau_rep"])

    # Inspection: If pf is above threshold, we are early in the horizon,
    # and we aren't already repairing.
    # We use risk_score to ensure we inspect the most critical components first.
    is_top = top(risk_score, c["num1"])
    inspect_mask = (pf > c["tau_ins"]) & (t < c["time_limit"]) & is_top

    # Determine actions
    action = np.where(repair_mask, 2, 0)
    action = np.where(action == 0, np.where(inspect_mask, 1, 0), action)

    # Priority is pf to ensure the dispatcher acts on the most likely failed components
    return action, pf
