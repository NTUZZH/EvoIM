PARAMS = {
    # name: (value, low, high, scale)
    "num1":     (3,      1,   12,  "int"),
    "num2":     (3,      1,   10,  "int"),
    "tau_ins":  (0.0458, 0.0, 1.0, "linear"),
    "tau_rep":  (0.756,  0.0, 1.0, "linear"),
    "tau_maj":  (0.412,  0.0, 1.0, "linear"),
    "tau_repl": (0.419,  0.0, 1.0, "linear"),
}

def policy(assets, system, t, memory, c):
    cond = assets["cond_mean"]
    obs = assets["obs"]

    # Handle memory for forced replacement
    prev_obs = memory.get("prev_obs", np.zeros((assets["cond_mean"].shape[0], assets["cond_mean"].shape[1])))
    forced = (obs == c["num1"]) & (prev_obs == c["num1"])

    # Core logic using thresholds
    # 1. Replacement for very high condition or forced
    action = np.where(cond > c["tau_repl"], c["num1"], 0)
    action = np.where(forced, c["num1"], action)

    # 2. Major Repair for high condition
    action = np.where((cond > c["tau_rep"]) & (cond <= c["tau_repl"]), c["num2"], action)

    # 3. Minor Repair for moderate condition
    action = np.where((cond > c["tau_maj"]) & (cond <= c["tau_rep"]), 2, action)

    # 4. Inspection for low/medium condition to gather info
    # Logic: If condition is low but observation is high, or if condition is in middle range
    action = np.where((cond > c["tau_ins"]) & (cond <= c["tau_maj"]), 1, action)

    # 5. Fine-tune: If observation is bad (3 or 4) and we haven't replaced, consider repair
    action = np.where((obs >= c["num2"]) & (cond <= c["tau_rep"]), 2, action)

    # Update memory
    memory["prev_obs"] = obs

    # Priority is based on expected severity of condition
    return action, cond
