PARAMS = {
    # name: (value, low, high, scale)
    "repair_pf_threshold":  (0.227,   0.01,  0.5,    "log"),
    "inspect_pf_threshold": (0.00658, 0.001, 0.2,    "log"),
    "risk_weight":          (136.0,   0.1,   1000.0, "log"),
    "min_steps_left":       (5,       1,     10,     "int"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    importance = assets["importance"]
    steps_left = system["steps_left"]

    # Calculate a risk-adjusted probability for repair
    # If risk-weighted pf is high, repair even if raw pf is low
    risk_score = pf * importance * c["risk_weight"]

    # Repair logic: high pf or high risk-weighted importance
    repair_cond = (pf > c["repair_pf_threshold"]) | (risk_score > c["repair_pf_threshold"])

    # Inspection logic: moderate pf, but not yet in repair territory
    # Reduced frequency by increasing threshold and checking steps_left
    inspect_cond = (pf > c["inspect_pf_threshold"]) & (~repair_cond) & \
                    (steps_left > c["min_steps_left"])

    action = np.zeros_like(pf)
    action[repair_cond] = 2
    action[inspect_cond] = 1

    # Priority is pf to ensure highest risk components are handled first if budget existed
    return action, pf
