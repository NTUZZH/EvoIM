PARAMS = {
    # name: (value, low, high, scale)
    "num3":       (5,     1,   12,  "int"),
    "num2":       (1,     1,   12,  "int"),
    "interval":   (8,     1,   50,  "int"),
    "threshold":  (2,     1,   4,   "int"),
    "top_k":      (1,     1,   12,  "int"),
    "tau_repl":   (0.789, 0.0, 1.0, "linear"),
    "tau_major":  (0.335, 0.0, 1.0, "linear"),
    "tau_repair": (0.238, 0.0, 1.0, "linear"),
}

def policy(assets, system, t, memory, c):
    observed = assets["obs"]
    cond_mean = assets["cond_mean"]
    traffic = assets["traffic"]

    # Determine base actions
    action = np.where(t % c["interval"] == 0, 1, 0)
    action = np.where(cond_mean > c["tau_repl"], c["num3"], action)
    action = np.where(cond_mean > c["tau_major"], c["num2"], action)
    action = np.where(cond_mean > c["tau_repair"], 2, action)
    action = np.where(observed >= c["threshold"], 2, action)

    # Priority is weighted by traffic and condition severity
    priority = traffic * (cond_mean + 1)

    # Budget/Strategy constraint: select only highest priority items to stay within budget
    chosen = top(priority, c["top_k"]) | (system["steps_until_renewal"] <= 1)
    action = np.where(chosen, action, 0)

    return action, priority
