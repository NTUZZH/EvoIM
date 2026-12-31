PARAMS = {
    # name: (value, low, high, scale)
    "num1":    (0.0344, 0.01,  1.0, "log"),
    "tau_rep": (0.0464, 0.001, 0.5, "log"),
    "tau_ins": (0.001,  0.001, 0.5, "log"),
    "imp_w":   (0.199,  0.0,   5.0, "linear"),
    "time_w":  (0.975,  0.0,   2.0, "linear"),
    "max_ins": (25,     1,     50,  "int"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    importance = assets["importance"]
    detected = assets["last_outcome"] == 1

    # Calculate risk-adjusted importance
    score = pf * (1.0 + importance * c["imp_w"])

    # Dynamic inspection threshold that increases slightly as time passes
    time_factor = 1.0 - (t / system["horizon"]) * c["time_w"]
    ins_threshold = c["tau_ins"] / (time_factor + c["num1"])

    # Action selection
    repair_action = np.where(detected & (pf > c["tau_rep"]), 2, 0)
    inspect_action = np.where(score > ins_threshold, 1, 0)

    # Budget constraint to reduce high inspection costs
    top_mask = top(score, c["max_ins"])
    inspect_action = np.where((inspect_action == 1) & ~top_mask, 0, inspect_action)

    # Final action: Repair overrides inspection
    action = np.where(repair_action == 2, 2, inspect_action)

    # Priority is the risk (importance * pf), ensuring most critical components are handled first
    priority = importance * pf

    return action, priority
