PARAMS = {
    # name: (value, low, high, scale)
    "num3":        (4,          1,         4,           "int"),
    "num4":        (2,          1,         4,           "int"),
    "tau_rep":     (0.38,       0.0,       1.0,         "linear"),
    "tau_maj":     (0.836,      0.0,       1.0,         "linear"),
    "tau_min":     (0.219,      0.0,       1.0,         "linear"),
    "tau_ins":     (0.251,      0.0,       1.0,         "linear"),
    "p_force":     (0.984,      0.0,       1.0,         "linear"),
    "top_k":       (22,         1,         178,         "int"),
    "prio_base":   (19400000.0, 1000000.0, 100000000.0, "log"),
    "prio_mult":   (14400000.0, 1000000.0, 100000000.0, "log"),
    "rep_penalty": (0.37,       0.1,       1.0,         "linear"),
    "ins_boost":   (1.33,       0.1,       2.0,         "linear"),
}

def policy(assets, system, t, memory, c):
    cond = assets["cond_mean"]
    p4 = assets["pf"]
    prev_obs = memory.get("prev_obs", np.zeros_like(assets["obs"]))
    is_forced = (assets["obs"] == c["num3"]) & (prev_obs == c["num3"])
    memory["prev_obs"] = assets["obs"]

    action = np.zeros_like(assets["obs"])
    action = np.where(is_forced, c["num4"], action)
    action = np.where((cond > c["tau_rep"]) | (p4 > c["p_force"]), c["num4"], action)
    action = np.where((cond > c["tau_maj"]) & (action == 0), c["num3"], action)
    action = np.where((cond > c["tau_min"]) & (action == 0), 2, action)
    action = np.where((cond > c["tau_ins"]) & (action == 0), 1, action)

    priority = cond * c["prio_base"] + p4 * c["prio_mult"]
    priority = np.where(action == c["num4"], priority * c["rep_penalty"], priority)
    priority = np.where(action == 1, priority * c["ins_boost"], priority)

    # Use traffic/capacity ratio to prioritize high-impact segments for high-priority actions
    priority = priority * (1.0 + (assets["traffic"] / (assets["capacity"] + 1.0)))

    chosen = top(priority, c["top_k"]) | (system["steps_until_renewal"] <= 1)
    action = np.where(chosen, action, 0)

    return action, priority
