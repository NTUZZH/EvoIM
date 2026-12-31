PARAMS = {
    # name: (value, low, high, scale)
    "num1":           (1,     1,   4,     "int"),
    "num2":           (100.0, 1.0, 100.0, "log"),
    "interval":       (44,    1,   50,    "int"),
    "threshold":      (2,     1,   4,     "int"),
    "top_k":          (47,    1,   60,    "int"),
    "maj_threshold":  (4,     1,   4,     "int"),
    "rep_priority":   (23.5,  0.1, 100.0, "log"),
    "major_rep_prio": (0.604, 0.1, 1.0,   "linear"),
    "traffic_weight": (0.515, 0.1, 10.0,  "linear"),
}

def policy(assets, system, t, memory, c):
    obs = assets["obs"]
    forced = (obs == c["num1"]) & (memory.get("obs_prev", np.zeros_like(obs)) == c["num1"])
    action = np.where(forced, REPLACE, np.full(obs.shape, NO_ACTION))
    action = np.where(obs >= c["rep_priority"], REPLACE, action)
    action = np.where((obs >= c["maj_threshold"]) & (obs < c["rep_priority"]), MAJOR_REPAIR, action)
    action = np.where((obs >= c["threshold"]) & (obs < c["maj_threshold"]), REPAIR, action)
    action = np.where(t % c["interval"] == 0, INSPECT, action)
    priority = np.where(action == REPLACE, c["rep_priority"],
                         np.where(action == MAJOR_REPAIR, c["major_rep_prio"], 1.0))
    priority = priority * (1.0 - assets["length"] / c["num2"]) * (assets["traffic"] / c["traffic_weight"])
    chosen = top(priority, c["top_k"]) | (system["steps_until_renewal"] <= 1)
    action = np.where(chosen, action, NO_ACTION)
    return action, priority
