PARAMS = {
    # name: (value, low, high, scale)
    "num1":              (7,      1,   12,  "int"),
    "num2":              (2,      1,   10,  "int"),
    "p4_replace_thresh": (0.821,  0.0, 1.0, "linear"),
    "p3_major_thresh":   (0.0267, 0.0, 1.0, "linear"),
    "p2_minor_thresh":   (0.647,  0.0, 1.0, "linear"),
    "p1_inspect_thresh": (0.0542, 0.0, 1.0, "linear"),
    "term_w":            (0.276,  0.0, 1.0, "linear"),
}

def policy(assets, system, t, memory, c):
    p1, p2, p3, p4 = assets["p_state1"], assets["p_state2"], assets["p_state3"], assets["p_state4"]
    obs = assets["obs"]
    prev_obs = memory.get("prev_obs", np.zeros_like(obs))
    cond = assets["cond_mean"]

    # Forced replacement logic
    is_forced = (obs == c["num1"]) & (prev_obs == c["num1"])

    # Decision logic
    do_replace = is_forced | (p4 > c["p4_replace_thresh"])
    do_major = (p3 > c["p3_major_thresh"]) & (obs >= c["num2"]) & ~do_replace
    do_minor = (p2 > c["p2_minor_thresh"]) & (obs >= c["num2"]) & ~do_replace & ~do_major
    do_inspect = (cond > c["p1_inspect_thresh"]) & ~do_replace & ~do_major & ~do_minor

    action = np.zeros((p4.shape[0], p4.shape[1]), dtype=int)
    action[do_replace] = c["num1"]
    action[do_major] = c["num2"]
    action[do_minor] = 2
    action[do_inspect] = 1

    # Priority based on terminal cost risk
    priority = (p4 + p3 + p2) * c["term_w"]

    memory["prev_obs"] = obs
    return action, priority
