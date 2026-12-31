PARAMS = {
    # name: (value, low, high, scale)
    "num1":              (11,    1,   12,    "int"),
    "num_replace":       (2,     0,   4,     "int"),
    "num_major":         (3,     0,   4,     "int"),
    "num_repair":        (0,     0,   4,     "int"),
    "num_inspect":       (1,     0,   4,     "int"),
    "threshold_replace": (0.211, 0.0, 1.0,   "linear"),
    "threshold_major":   (0.883, 0.0, 1.0,   "linear"),
    "threshold_repair":  (0.565, 0.0, 1.0,   "linear"),
    "inspect_freq":      (30,    1,   50,    "int"),
    "priority_mult":     (1.06,  1.0, 100.0, "linear"),
    "top_k":             (1,     1,   12,    "int"),
}

def policy(assets, system, t, memory, c):
    obs = assets["obs"]
    pf = assets["pf"]
    p4 = assets["p_state4"]
    cond_mean = assets["cond_mean"]
    prev_obs = memory.get("prev_obs", np.full(obs.shape, -1))

    action = np.full(obs.shape, 0)

    # Inspection: Periodic or high uncertainty
    is_periodic = (t % c["inspect_freq"] == 0)
    uncertainty = (assets["p_state0"] + assets["p_state4"]) < 0.5
    action = np.where(is_periodic | uncertainty, c["num_inspect"], action)

    # Forced replacement
    forced = (obs == c["num1"]) & (prev_obs == c["num1"])

    # Decision Logic
    # Replace if probability of class 4 is high or mean condition is very high
    replace_cond = (pf >= c["threshold_replace"]) | (cond_mean >= c["threshold_replace"]) | forced
    action = np.where(replace_cond, c["num_replace"], action)

    # Major Repair if condition is high
    major_cond = (cond_mean >= c["threshold_major"]) & (action == 0)
    action = np.where(major_cond, c["num_major"], action)

    # Minor Repair if condition is moderate
    repair_cond = (cond_mean >= c["threshold_repair"]) & (action == 0)
    action = np.where(repair_cond, c["num_repair"], action)

    # Priority: Traffic weight + state risk
    priority = assets["traffic"] * (1.0 + cond_mean * 2.0) + (p4 * c["priority_mult"])

    # Budget Management:
    # If action is expensive, only allow if in top_k or near budget renewal
    is_expensive = (action == c["num_replace"]) | (action == c["num_major"])
    near_renewal = (system["steps_until_renewal"] <= 1)
    chosen = top(priority, c["top_k"]) | near_renewal

    # Override expensive actions if not prioritized or if budget is tight
    action = np.where(is_expensive & ~chosen, 0, action)

    memory["prev_obs"] = obs
    return action, priority
