PARAMS = {
    # name: (value, low, high, scale)
    "rep_pf_thresh":  (0.168,   0.0, 1.0,  "linear"),
    "ins_pf_thresh":  (0.0045,  0.0, 1.0,  "linear"),
    "ins_imp_thresh": (0.00268, 0.0, 1.0,  "linear"),
    "time_scale":     (2.49,    0.1, 10.0, "linear"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    imp = assets["importance"]
    detected = (assets["last_outcome"] == 1)

    # Repair logic: If detected and pf is significant, repair immediately.
    # This addresses the low repair count in the parent rule.
    repair_cond = detected & (pf > c["rep_pf_thresh"])

    # Inspection logic: Use a lower threshold and weight by importance.
    # This reduces the over-inspection that caused high campaign costs.
    time_factor = (system["steps_left"] / c["time_scale"])
    inspect_cond = (pf > c["ins_pf_thresh"]) & (imp * time_factor > c["ins_imp_thresh"]) & (~repair_cond)

    # Priority is based on importance to ensure the most critical components are handled first.
    action = np.where(repair_cond, 2, np.where(inspect_cond, 1, 0))

    return action, imp
