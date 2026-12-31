PARAMS = {
    # name: (value, low, high, scale)
    "tau_rep": (0.0383,  0.001,  0.3,  "log"),
    "tau_ins": (0.00349, 0.0001, 0.05, "log"),
    "end":     (5,       0,      15,   "int"),
}

def policy(assets, system, t, memory, c):
    # repair when the failure probability is high
    rep = assets["pf"] > c["tau_rep"]
    # inspect when the next-step failure probability is above threshold, before the final steps, and not repaired
    ins = (assets["pf_next"] > c["tau_ins"]) & (system["steps_left"] > c["end"]) & ~rep
    action = 2 * rep + ins
    return action, assets["pf"]
