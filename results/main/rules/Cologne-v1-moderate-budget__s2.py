PARAMS = {
    # name: (value, low, high, scale)
    "num1":     (0.00259, 0.0001, 0.01, "log"),
    "interval": (46,      1,      50,   "int"),
    "tau_ins":  (0.17,    0.0,    1.0,  "linear"),
    "tau_rep":  (0.192,   0.0,    1.0,  "linear"),
    "top_k":    (5,       1,      60,   "int"),
}

def policy(assets, system, t, memory, c):
    observed = assets["obs"]
    condition = assets["cond_mean"]
    priority = condition - (assets["length"] * c["num1"])
    action = np.where(t % c["interval"] == 0, INSPECT, np.full(observed.shape, NO_ACTION))
    action = np.where(condition > c["tau_ins"], INSPECT, action)
    action = np.where(condition > c["tau_rep"], REPAIR, action)
    chosen = top(priority, c["top_k"]) | (system["steps_until_renewal"] <= 1)
    action = np.where(chosen, action, NO_ACTION)
    return action, priority
