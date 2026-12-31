PARAMS = {
    # name: (value, low, high, scale)
    "ins_thresh_0":   (0.000232, 0.0001, 0.1, "log"),
    "ins_thresh_1":   (0.0062,   0.0001, 0.1, "log"),
    "rep_thresh":     (0.001,    0.001,  0.1, "log"),
    "risk_growth":    (0.0445,   1e-06,  0.1, "log"),
    "min_steps_left": (2,        1,      20,  "int"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    pf_next = assets["pf_next"]
    importance = assets["importance"]
    level = assets["level"]
    steps_left = system["steps_left"]

    # Calculate risk-based trigger
    risk_val = (pf_next - pf) * importance

    # Thresholds for inspection based on level
    thresh = np.where(level == 0, c["ins_thresh_0"], c["ins_thresh_1"])

    # Action 1: Inspection if pf_next exceeds threshold and we have time
    # We use a buffer of steps_left to ensure we don't inspect at the very end
    ins_mask = (pf_next > thresh) & (steps_left > c["min_steps_left"])

    # Action 2: Repair if we have a detection and the probability is high
    # The "last_outcome" == 1 ensures we only repair after a confirmed detection
    # This naturally prevents double repairs in the same step or consecutive steps
    # since a repair resets the state.
    repair_cond = (assets["last_outcome"] == 1) & \
                   (pf > c["rep_thresh"]) & \
                   (level < 2) & \
                   (steps_left > c["min_steps_left"])

    # Combine actions: Repair takes precedence over Inspection
    action = np.where(repair_cond, 2, np.where(ins_mask | (risk_val > c["risk_growth"]), 1, 0))

    return action, pf
