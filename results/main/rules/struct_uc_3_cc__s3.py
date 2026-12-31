PARAMS = {
    # name: (value, low, high, scale)
    "interval": (15, 1, 30, "int"),
    "count":    (3,  1, 3,  "int"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    due = (t > 0) and (t % c["interval"] == 0)
    action = np.where(due & top(pf, c["count"]), INSPECT, NO_ACTION)
    action = np.where(assets["last_outcome"] == 1, REPAIR, action)
    return action, pf
