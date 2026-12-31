PARAMS = {
    # name: (value, low, high, scale)
    "num4":        (3,     1,      10,      "int"),
    "num5":        (55,    1,      60,      "int"),
    "num1":        (4,     4,      5,       "int"),
    "num2":        (112.0, 100.0,  10000.0, "log"),
    "num3":        (0.367, 0.01,   1.0,     "log"),
    "tau_rep":     (0.11,  0.0,    1.0,     "linear"),
    "tau_replace": (0.971, 0.0,    1.0,     "linear"),
    "top_k":       (22,    1,      178,     "int"),
    "p_maj":       (1.31,  1.0,    50.0,    "linear"),
    "p_rep":       (79.4,  1.0,    100.0,   "linear"),
    "rep_penalty": (-37.5, -100.0, 0.0,     "linear"),
}

def policy(assets, system, t, memory, c):
    cond = assets["cond_mean"]
    p4 = assets["p_state4"]
    obs = assets["obs"]

    prev_obs = memory.get("prev_obs", np.full(assets["obs"].shape, -1))
    forced = (obs == c["num1"]) & (prev_obs == c["num1"])

    # Simplified action selection: Replace > Major/Minor Repair > No Action
    action = np.where(forced, c["num1"], 0)
    action = np.where((p4 > c["tau_replace"]) | (cond > c["tau_replace"]), c["num1"], action)
    # Combine repairs into one category for simplicity
    action = np.where((cond > c["tau_rep"]), c["num4"], action)
    # Re-apply minor repair specifically if the condition is lower than major
    # However, to keep it simple and close to parent, we use a direct mapping
    action = np.where((cond > c["tau_rep"]) & (cond <= c["tau_replace"]), 2, action)
    # Special case for inspection
    action = np.where(t % c["num5"] == 0, 1, action)

    priority = (cond * c["num2"]) - (assets["length"] * c["num3"])
    priority = np.where(action == c["num1"], priority + c["p_rep"], priority)
    priority = np.where(action == c["num4"], priority + c["p_maj"], priority)
    priority = np.where(action == 2, priority + c["rep_penalty"], priority)

    chosen = top(priority, c["top_k"]) | (system["steps_until_renewal"] <= 1)
    final_action = np.where(chosen | forced, action, 0)

    memory["prev_obs"] = obs
    return final_action, priority
