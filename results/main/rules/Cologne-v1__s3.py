PARAMS = {
    # name: (value, low, high, scale)
    "interval":  (40, 1, 50, "int"),
    "threshold": (2,  1, 4,  "int"),
    "top_k":     (54, 1, 60, "int"),
}

def policy(assets, system, t, memory, c):
    observed = assets["obs"]
    priority = -assets["length"]
    action = np.where(t % c["interval"] == 0, INSPECT, np.full(observed.shape, NO_ACTION))
    action = np.where(observed >= c["threshold"], REPAIR, action)
    chosen = top(priority, c["top_k"]) | (system["steps_until_renewal"] <= 1)
    action = np.where(chosen, action, NO_ACTION)
    return action, priority
