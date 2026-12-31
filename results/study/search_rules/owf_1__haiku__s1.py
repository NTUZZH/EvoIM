PARAMS = {
    # name: (value, low, high, scale)
    "tau_rep": (0.000239, 1e-06, 0.5, "log"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    action = np.where(assets["level"] == 0, INSPECT, NO_ACTION)
    action = np.where((assets["last_outcome"] == 1) & (pf > c["tau_rep"]), REPAIR, action)
    return action, pf
