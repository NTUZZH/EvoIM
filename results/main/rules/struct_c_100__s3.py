PARAMS = {
    # name: (value, low, high, scale)
    "num1":           (4,       1,     15,  "int"),
    "ins_threshold":  (0.00956, 0.001, 0.1, "log"),
    "rep_threshold":  (0.0781,  0.01,  0.9, "linear"),
    "rep_importance": (0.996,   0.0,   1.0, "linear"),
    "ins_count":      (68,      1,     100, "int"),
    "risk_mult":      (3.17,    0.1,   5.0, "linear"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    last_out = assets["last_outcome"]
    importance = assets["importance"]
    steps_left = system["steps_left"]

    # Repair logic: Detect + (High PF or High Importance)
    # Reduced rep_threshold to be more selective
    rep_cond = (last_out == 1) & ((pf > c["rep_threshold"]) | (importance > c["rep_importance"]))

    # Inspection logic: Target high risk/importance components
    # Use a smaller ins_count to avoid the inspection cost explosion seen in the tail
    ins_score = pf * importance * (1.0 + system["pf_sys"])

    # Only inspect if it's early/mid game and not already flagged for repair
    ins_mask = (pf > c["ins_threshold"]) & (steps_left > c["num1"]) & (~rep_cond)

    # Select top components for inspection to stay within budget
    top_ins = top(ins_score, c["ins_count"], mask=ins_mask)
    ins_cond = top_ins & (~rep_cond)

    # Execute actions
    action = np.where(rep_cond, 2, np.where(ins_cond, 1, 0))

    # Priority is driven by the potential risk reduction
    priority = pf * importance * (1.0 + c["risk_mult"] * system["pf_sys"])

    return action, priority
