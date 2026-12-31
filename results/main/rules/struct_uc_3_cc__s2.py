PARAMS = {
    # name: (value, low, high, scale)
    "interval": (15, 1, 30, "int"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    last_outcome = assets["last_outcome"]

    # Action logic
    # 1. Repair if a detection occurred in the previous step
    action = np.where(last_outcome == 1, 2, 0)

    # 2. Inspect at a fixed interval for all components
    # This mimics the expert heuristic of ~1 inspection per component per campaign
    is_inspection_step = (t > 0) & (t % c["interval"] == 0)
    action = np.where(is_inspection_step, 1, action)

    # Priority is based on pf to handle components with higher failure probability first
    return action, pf
