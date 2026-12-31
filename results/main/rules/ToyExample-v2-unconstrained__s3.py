PARAMS = {
    # name: (value, low, high, scale)
    "num1":     (5,      3,   5,   "int"),
    "tau_ins":  (0.0725, 0.0, 1.0, "linear"),
    "tau_rep":  (0.377,  0.0, 1.0, "linear"),
    "p4_limit": (0.942,  0.0, 1.0, "linear"),
}

def policy(assets, system, t, memory, c):
    condition = assets["cond_mean"]
    p4 = assets["p_state4"]
    obs_prev = memory.get("obs", np.zeros_like(assets["obs"]))

    # Forced replacement: observed in class 4 for two consecutive steps
    forced = (assets["obs"] == c["num1"]) & (obs_prev == c["num1"])

    # Basic logic: Inspect if condition is moderate, Repair if high, Replace if critical
    action = np.where(condition > c["tau_ins"], 1, 0)
    action = np.where(condition > c["tau_rep"], 2, action)

    # If p4 is very high, skip repair and go to replacement to avoid high repair costs in tail
    action = np.where(p4 > c["p4_limit"], c["num1"], action)

    # Apply forced replacement override
    action = np.where(forced, c["num1"], action)

    # Save observation for memory
    memory["obs"] = assets["obs"].copy()

    return action, condition
