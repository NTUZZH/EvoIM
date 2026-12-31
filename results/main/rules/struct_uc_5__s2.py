PARAMS = {
    # name: (value, low, high, scale)
    "repair_threshold":  (0.0581,  0.001, 0.5, "linear"),
    "inspect_threshold": (0.00222, 0.001, 0.5, "linear"),
    "ins_interval":      (5,       1,     10,  "int"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    importance = assets["importance"]

    # Logic to identify components needing repair based on failure probability
    repair_mask = (pf > c["repair_threshold"])

    # Logic to identify components for inspection:
    # Must be above threshold, at specific interval, and not already marked for repair
    inspect_mask = (pf > c["inspect_threshold"]) & \
                    (assets["steps_since_inspection"] % c["ins_interval"] == 0) & \
                    (~repair_mask)

    # Action assignment
    action = np.zeros(pf.shape, dtype=int)
    action[repair_mask] = 2
    action[inspect_mask] = 1

    # Priority is the expected risk impact
    priority = pf * importance

    return action, priority
