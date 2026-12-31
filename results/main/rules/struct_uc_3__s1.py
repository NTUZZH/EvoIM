PARAMS = {
    # name: (value, low, high, scale)
    "repair_pf_threshold":  (0.0575,  0.01,  0.2,   "log"),
    "inspect_pf_threshold": (0.00406, 0.001, 0.1,   "log"),
    "importance_weight":    (22.6,    0.1,   500.0, "log"),
    "min_steps_left":       (5,       1,     20,    "int"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    importance = assets["importance"]
    steps_left = system["steps_left"]

    # Calculate a risk score combining probability of failure and system importance
    # High importance components are prioritized for repair if pf is high
    risk_score = pf * importance

    # Repair logic: trigger if pf is high or risk score exceeds a threshold
    # This addresses the "repair" and "risk" costs
    repair_mask = (pf > c["repair_pf_threshold"]) | (risk_score > c["importance_weight"])

    # Inspection logic: reduce frequency to avoid high inspection costs
    # Only inspect if we have enough steps left and the pf is in a moderate range
    # Also avoid inspecting if we are already repairing
    inspect_mask = (pf > c["inspect_pf_threshold"]) & \
                    (pf < c["repair_pf_threshold"]) & \
                    (steps_left > c["min_steps_left"]) & \
                    (~repair_mask)

    # Use memory to limit inspections per component if needed (optional refinement)
    # Since we can't use loops/comprehensions, we rely on the thresholds.

    action = np.zeros(pf.shape, dtype=int)
    action[repair_mask] = 2
    action[inspect_mask] = 1

    # Priority is based on pf to ensure the most critical components are handled first
    priority = pf

    return action, priority
