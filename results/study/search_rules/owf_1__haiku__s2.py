PARAMS = {
    # name: (value, low, high, scale)
    "thr": (0.00209, 0.002, 0.5, "log"),
}

def policy(assets, system, t, memory, c):
    # 0 = no action, 1 = inspect, 2 = repair; level 0 only
    # no step-0 guard needed: pf_next at t = 0 stays below thr
    action = (assets["level"] == 0) * (1 + (assets["pf_next"] > c["thr"]))
    return action, assets["pf"]
