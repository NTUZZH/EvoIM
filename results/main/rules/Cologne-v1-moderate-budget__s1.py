PARAMS = {
    # name: (value, low, high, scale)
    "num1":              (2,     1,   12,    "int"),
    "num2":              (6,     1,   10,    "int"),
    "num3":              (110,   1,   120,   "int"),
    "replace_threshold": (1.23,  1.0, 4.0,   "linear"),
    "major_threshold":   (2.88,  1.0, 4.0,   "linear"),
    "repair_threshold":  (2.66,  1.0, 4.0,   "linear"),
    "inspect_freq":      (5,     1,   20,    "int"),
    "priority_scale":    (32.0,  1.0, 100.0, "linear"),
    "length_weight":     (0.474, 0.1, 2.0,   "linear"),
    "p4_risk_weight":    (40.5,  1.0, 50.0,  "linear"),
}

def policy(assets, system, t, memory, c):
    obs = assets["obs"]
    prev_obs = memory.get("prev_obs", np.zeros_like(obs))

    # Forced replacement logic
    forced = (obs == c["num1"]) & (prev_obs == c["num1"])

    # Action Selection
    # We prioritize Replacement for very high risk, Major Repair for high, Minor for moderate.
    # Inspection is only for lower states to improve belief.
    action = np.full(obs.shape, 0)

    # Order of operations: Replacement > Major Repair > Minor Repair > Inspect
    action = np.where(obs >= c["replace_threshold"], c["num1"], action)
    action = np.where((obs >= c["major_threshold"]) & (obs < c["replace_threshold"]), c["num2"], action)
    action = np.where((obs >= c["repair_threshold"]) & (obs < c["major_threshold"]), 2, action)

    # Inspection for low condition states on specific intervals
    is_inspect_step = (t % c["inspect_freq"] == 0)
    action = np.where(is_inspect_step & (obs < c["repair_threshold"]), 1, action)

    # Forced replacement always takes precedence
    action = np.where(forced, c["num1"], action)

    # Priority Calculation
    # High priority for components with high condition index (obs) and long lengths
    # and a heavy weight on p_state4 to prevent forced replacements.
    priority = (obs * c["p4_risk_weight"]) + (assets["length"] * c["length_weight"]) + (assets["pf"] * c["priority_scale"])

    # Budget constraint: Use top_k to select the most critical actions
    # Since n=60, we allow all if budget is huge, but generally limit to top 40 to stay safe.
    # The dispatcher handles the actual budget, but we prioritize the most critical ones.
    mask = top(priority, c["num3"])
    action = np.where(mask, action, 0)

    memory["prev_obs"] = obs.copy()

    return action, priority
