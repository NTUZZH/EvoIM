PARAMS = {
    # name: (value, low, high, scale)
    "repair_threshold":  (0.045, 0.001, 0.5, "log"),
    "inspect_threshold": (0.002, 0.001, 0.5, "log"),
    "risk_importance":   (1.5,   0.1,   5.0, "linear"),
    "min_steps_left":    (4,     1,     30,  "int"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    importance = assets["importance"]
    steps_left = system["steps_left"]

    # Component state indicators
    is_failed_likely = pf > c["repair_threshold"]
    is_degrading = (pf <= c["repair_threshold"]) & (pf > c["inspect_threshold"])

    # Actions
    # Rule: If high risk, repair. If moderate risk and enough time left, inspect.
    # The goal is to increase repair frequency to match the expert heuristic (0.28).
    action = np.zeros(pf.shape, dtype=np.int32)

    # Repair logic
    action = np.where(is_failed_likely, 2, action)

    # Inspection logic (only if not repairing and pf is in the monitoring band)
    # Added steps_left check to avoid useless inspections at the very end.
    inspect_mask = is_degrading & (steps_left > c["min_steps_left"])
    action = np.where(inspect_mask, 1, action)

    # Priority: prioritize components with highest risk impact
    priority = pf * importance * c["risk_importance"]

    return action, priority
