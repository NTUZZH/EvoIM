PARAMS = {
    # name: (value, low, high, scale)
    "pf_trigger":    (0.00117, 0.001, 0.2, "log"),
    "imp_threshold": (0.00193, 0.0,   1.0, "linear"),
    "rep_min_pf":    (0.0537,  0.05,  0.9, "log"),
    "time_scale":    (0.892,   0.0,   1.0, "linear"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    imp = assets["importance"]
    last_outcome = assets["last_outcome"]
    steps_left = system["steps_left"]
    horizon = system["horizon"]

    # Repair condition: Detection occurred and probability of failure is significant.
    # This covers the high-impact repairs identified in the feedback.
    repair_mask = (last_outcome == 1) & (pf > c["rep_min_pf"])

    # Inspection condition: Probability of failure exceeds trigger and component is important.
    # Time factor ensures we don't waste inspections at the very end of the horizon.
    time_factor = steps_left / horizon
    inspect_mask = (pf > c["pf_trigger"]) & (imp > c["imp_threshold"]) & (time_factor > (1.0 - c["time_scale"]))

    # Determine action: prioritize Repair (2) over Inspection (1)
    action = np.where(repair_mask, 2, 0)
    action = np.where(inspect_mask & (action == 0), 1, action)

    # Priority is pf as requested (no budget, so priority doesn't change outcome)
    return action, pf
