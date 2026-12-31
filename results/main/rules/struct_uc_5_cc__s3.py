PARAMS = {
    # name: (value, low, high, scale)
    "repair_threshold":  (0.0172, 0.005, 0.05,   "linear"),
    "inspect_threshold": (0.0998, 0.001, 0.1,    "linear"),
    "risk_factor":       (1170.0, 100.0, 5000.0, "log"),
    "min_steps_left":    (6,      1,     10,     "int"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    pf_next = assets["pf_next"]
    importance = assets["importance"]
    last_outcome = assets["last_outcome"]

    # Calculate risk weight
    risk_score = pf_next * importance * c["risk_factor"]

    # Logic for repair: detected and risk exceeds threshold
    detected = (last_outcome == 1)
    repair_cond = detected & (pf > c["repair_threshold"]) & (risk_score > 0.5)

    # Logic for inspection: risk exceeds threshold and enough time remains
    time_factor = (t < system["horizon"] - c["min_steps_left"])
    inspect_cond = (risk_score > c["inspect_threshold"]) & time_factor

    # Select actions
    # Use repair if condition met, otherwise inspect if condition met
    action_repair = np.where(repair_cond, 2, 0)
    action_inspect = np.where(inspect_cond & (action_repair == 0), 1, 0)

    action = np.where(action_repair == 2, 2, action_inspect)

    # Priority is the weight of the component to the system risk
    priority = pf * importance

    return action, priority
