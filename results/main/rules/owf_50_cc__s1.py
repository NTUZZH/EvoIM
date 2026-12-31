PARAMS = {
    # name: (value, low, high, scale)
    "repair_thresh_0": (0.000517, 0.0005, 0.2,  "log"),
    "repair_thresh_1": (0.000194, 0.0001, 0.2,  "log"),
    "inspect_thresh":  (0.000368, 0.0001, 0.1,  "log"),
    "imp_min":         (0.0113,   0.01,   1.0,  "log"),
    "priority_scale":  (5.2,      1.0,    50.0, "linear"),
    "t_scale":         (3.86,     1.0,    30.0, "linear"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    pf_next = assets["pf_next"]
    imp = assets["importance"]
    level = assets["level"]
    detected = assets["last_outcome"] == 1

    # Logic for repairs: Lower thresholds to trigger more repairs, especially for level 1
    # Use detected flag to ensure we are acting on known failures.
    rep_thresh = np.where(level == 0, c["repair_thresh_0"], c["repair_thresh_1"])
    repair_mask = (pf_next > rep_thresh) & (detected) & (imp > c["imp_min"]) & (level < 2)

    # Logic for inspections: Balance inspection frequency to avoid over-inspection
    # and ensure high-importance components are checked.
    # Inspection is more likely if pf is high or if the level is 0.
    t_factor = t / c["t_scale"]
    inspect_mask = (pf > c["inspect_thresh"] * (1.0 - t_factor)) & \
                    (pf <= rep_thresh) & \
                    (imp > c["imp_min"] * 0.5) & \
                    (level < 2)

    actions = np.zeros(pf.shape, dtype=int)
    # Repair takes precedence over inspection if both are triggered
    actions[repair_mask] = 2
    actions[inspect_mask] = 1

    # Priority is the risk weight (importance * probability of failure)
    priority = pf_next * imp * c["priority_scale"]

    return actions, priority
