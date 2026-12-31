PARAMS = {
    # name: (value, low, high, scale)
    "interval":       (8,       1,     20,  "int"),
    "count":          (3,       1,     4,   "int"),
    "min_steps_left": (4,       0,     20,  "int"),
    "tau_ins":        (0.00565, 0.001, 0.5, "log"),
    "tau_rep":        (0.174,   0.001, 0.5, "log"),
    "re_inspect_gap": (4,       1,     10,  "int"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    last_outcome = assets["last_outcome"]
    steps_left = system["steps_left"]
    importance = assets["importance"]

    is_interval = (t > 0) and (t % c["interval"] == 0)
    risk_score = pf * importance
    is_stale = (assets["steps_since_inspection"] > c["re_inspect_gap"])
    should_inspect = (is_interval) | (risk_score > c["tau_ins"]) | is_stale

    action = np.where(should_inspect & top(pf > c["tau_ins"], c["count"]) & (steps_left > c["min_steps_left"]), 1, 0)

    should_repair = (last_outcome == 1) | (pf > c["tau_rep"])
    action = np.where(should_repair & (steps_left > c["min_steps_left"]), 2, action)

    action = np.where(assets["level"] == 2, 0, action)

    return action, pf * importance
