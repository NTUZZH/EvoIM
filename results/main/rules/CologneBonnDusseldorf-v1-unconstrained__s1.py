PARAMS = {
    # name: (value, low, high, scale)
    "num1":      (10,      1,   12,  "int"),
    "tau_ins":   (0.329,   0.0, 0.5, "linear"),
    "tau_minor": (0.497,   0.0, 0.5, "linear"),
    "tau_major": (0.00967, 0.0, 0.5, "linear"),
    "tau_repl":  (0.484,   0.0, 0.5, "linear"),
    "major_act": (2,       1,   4,   "int"),
    "repl_act":  (2,       1,   4,   "int"),
}

def policy(assets, system, t, memory, c):
    obs = assets["obs"]
    p4 = assets["p_state4"]
    p3 = assets["p_state3"]
    p2 = assets["p_state2"]
    p1 = assets["p_state1"]

    prev_obs = memory.get("prev_obs", np.full(obs.shape, -1))
    memory["prev_obs"] = obs

    action = np.zeros(obs.shape, dtype=int)

    # 1. Inspection
    action = np.where(p1 > c["tau_ins"], 1, action)

    # 2. Minor Repair
    action = np.where((p2 > c["tau_minor"]) & (obs >= 2), 2, action)

    # 3. Major Repair
    action = np.where((p3 > c["tau_major"]) & (obs >= 2), c["major_act"], action)

    # 4. Replacement (Forced or High Probability)
    forced = (obs == c["num1"]) & (prev_obs == c["num1"])
    action = np.where((p4 > c["tau_repl"]) | forced, c["repl_act"], action)

    return action, assets["length"]
