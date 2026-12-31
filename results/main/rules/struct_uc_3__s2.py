PARAMS = {
    # name: (value, low, high, scale)
    "repair_pf_limit":  (0.0597,  0.01,  0.9,     "log"),
    "inspect_pf_limit": (0.00404, 0.001, 0.5,     "log"),
    "risk_threshold":   (49.5,    10.0,  20000.0, "log"),
    "min_steps_left":   (6,       1,     30,      "int"),
    "importance_scale": (7.94,    1.0,   500.0,   "log"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    importance = assets["importance"]
    steps_left = system["steps_left"]

    # Risk-based repair decision
    risk_score = pf * importance * c["importance_scale"]
    do_repair = (pf > c["repair_pf_limit"]) | (risk_score > c["risk_threshold"])

    # Inspection logic: only if not repairing and below repair threshold
    # Also avoid inspecting if very few steps are left to save costs
    do_inspect = (pf > c["inspect_pf_limit"]) & \
                  (pf <= c["repair_pf_limit"]) & \
                  (steps_left > c["min_steps_left"]) & \
                  (~do_repair)

    # Determine actions
    action = np.full(pf.shape, 0)
    action[do_repair] = 2
    action[do_inspect] = 1

    # Priority is the failure probability (higher pf = higher priority)
    priority = pf

    return action, priority
