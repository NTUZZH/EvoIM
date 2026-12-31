PARAMS = {
    # name: (value, low, high, scale)
    "num4":               (9.6,   1.0, 100.0, "log"),
    "num5":               (1.75,  0.5, 50.0,  "log"),
    "num1":               (4,     3,   4,     "int"),
    "num2":               (2.58,  0.1, 4.0,   "linear"),
    "num3":               (2,     1,   4,     "int"),
    "interval":           (8,     1,   10,    "int"),
    "threshold":          (2,     1,   4,     "int"),
    "top_k":              (1,     1,   12,    "int"),
    "replace_prob_limit": (0.935, 0.0, 1.0,   "linear"),
}

def policy(assets, system, t, memory, c):
    observed = assets["obs"]
    prev_obs = memory.get("prev_obs", np.full(observed.shape, 0))

    # Forced replacement logic
    forced = (observed == c["num1"]) & (prev_obs == c["num1"])

    # Proactive logic: Replace if prob of class 4 is high or mean condition is high
    proactive_replace = (assets["pf"] > c["replace_prob_limit"]) & (assets["cond_mean"] > c["num2"])

    # Determine Actions
    action = np.full(observed.shape, 0)
    # Priority 1: Forced or high risk in class 4
    action = np.where(forced | (proactive_replace & (observed == c["num1"])), c["num1"], action)
    # Priority 2: Major repair for high condition
    action = np.where((assets["cond_mean"] >= c["num3"]) & (action == 0), c["num3"], action)
    # Priority 3: Minor repair for medium condition
    action = np.where((observed >= c["threshold"]) & (action == 0), 2, action)

    # Inspection logic
    is_active = (action > 0)
    inspect_mask = (t % c["interval"] == 0) & (~is_active)
    action = np.where(inspect_mask, 1, action)

    # Priorities: Higher values get funded first.
    # Replacement/Major repair are prioritized over minor repairs/inspections.
    # Weights are scaled by traffic to prioritize critical infrastructure.
    weights = np.where(action == c["num1"], c["num4"],
                        np.where(action == c["num3"], c["num5"],
                                  np.where(action == 2, 2.0, 1.0)))
    priority = assets["traffic"] * weights

    # Dispatcher constraint: Only fund the top k highest priority requests
    # or any requests if budget is nearly empty.
    chosen = top(priority, c["top_k"]) | (system["steps_until_renewal"] <= 1)
    final_action = np.where(chosen, action, 0)

    memory["prev_obs"] = observed
    return final_action, priority
