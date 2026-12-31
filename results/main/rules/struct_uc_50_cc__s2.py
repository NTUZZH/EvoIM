PARAMS = {
    # name: (value, low, high, scale)
    "num1":              (0.202,    0.01,   1.0,     "log"),
    "repair_pf_limit":   (0.0581,   0.01,   0.5,     "log"),
    "risk_weight":       (0.191,    0.1,    10000.0, "log"),
    "inspect_pf_min":    (0.000948, 0.0001, 0.1,     "log"),
    "inspect_pf_max":    (0.0719,   0.01,   0.3,     "log"),
    "min_steps_left":    (4,        1,      30,      "int"),
    "importance_weight": (0.00232,  0.0,    1.0,     "linear"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    importance = assets["importance"]
    steps_left = system["steps_left"]

    # Calculate a risk score based on probability and importance
    # High importance components are prioritized for repair
    risk_score = pf * importance * c["risk_weight"]

    # Repair criteria: high failure probability or high risk score
    # Using a stricter repair pf limit to avoid unnecessary repairs
    do_repair = (pf > c["repair_pf_limit"]) | (risk_score > 1.0)

    # Inspection criteria: mid-range pf to catch issues before they become critical
    # and only when there is enough time left to benefit from the information
    do_inspect = (pf > c["inspect_pf_min"]) & \
                  (pf < c["inspect_pf_max"]) & \
                  (steps_left > c["min_steps_left"]) & \
                  (importance > c["importance_weight"])

    action = np.zeros(pf.shape, dtype=int)

    # Action assignment
    # Repair overrides inspection if both are triggered
    action[do_inspect] = 1
    action[do_repair] = 2

    # To control campaign costs, we can slightly prune actions if they are too numerous
    # However, since the budget is not applicable, we rely on the thresholds.
    # We use a small check to ensure we don't over-repair in the tail.
    tail_repair_mask = (pf > c["num1"]) & (importance < c["num1"])
    action[tail_repair_mask] = 0

    priority = pf
    return action, priority
