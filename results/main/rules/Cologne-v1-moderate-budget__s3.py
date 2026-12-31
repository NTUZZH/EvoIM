PARAMS = {
    # name: (value, low, high, scale)
    "num1":                (5,         1,        10,         "int"),
    "num2":                (2,         1,        10,         "int"),
    "p_replace_threshold": (0.399,     0.0,      1.0,        "linear"),
    "p_major_threshold":   (0.225,     0.0,      1.0,        "linear"),
    "p_minor_threshold":   (0.27,      0.0,      1.0,        "linear"),
    "inspection_freq":     (30,        1,        50,         "int"),
    "priority_weight":     (5650000.0, 100000.0, 10000000.0, "linear"),
    "replace_priority":    (7430000.0, 100000.0, 10000000.0, "linear"),
    "top_k":               (5,         1,        60,         "int"),
    "l_scale":             (2.54,      0.0,      5.0,        "linear"),
}

def policy(assets, system, t, memory, c):
    observed = assets["obs"]
    prev_obs = memory.get("prev_obs", np.full(observed.shape, -1))
    memory["prev_obs"] = observed.copy()

    action = np.zeros(observed.shape, dtype=int)
    forced = (observed == c["num1"]) & (prev_obs == c["num1"])

    replace_mask = (observed == c["num1"]) | (assets["p_state4"] > c["p_replace_threshold"])
    major_mask = (assets["cond_mean"] > c["p_major_threshold"]) | (observed >= c["num2"])
    minor_mask = (assets["cond_mean"] > c["p_minor_threshold"]) & (observed >= c["num2"])

    action = np.where(replace_mask, c["num1"], action)
    action = np.where(major_mask, c["num2"], action)
    action = np.where(minor_mask, 2, action)

    inspect_mask = (t % c["inspection_freq"] == 0) & (observed < c["num2"]) & (action == 0)
    action = np.where(inspect_mask, 1, action)

    urgency = assets["cond_mean"] + assets["pf"]
    priority = (action * c["replace_priority"]) + (urgency * c["priority_weight"]) + (assets["length"] * c["l_scale"])

    chosen = top(priority, c["top_k"]) | (system["steps_until_renewal"] <= 1)
    final_action = np.where(chosen, action, 0)
    final_action = np.where(forced, c["num1"], final_action)

    return final_action, priority
