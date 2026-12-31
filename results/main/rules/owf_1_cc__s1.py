PARAMS = {
    # name: (value, low, high, scale)
    "interval":      (4,  1,  20, "int"),
    "count":         (2,  1,  2,  "int"),
    "horizon_limit": (14, 10, 20, "int"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    importance = assets["importance"]

    # Score components by failure probability and their impact on system risk
    score = pf * importance

    # Periodic inspection of the most critical components
    due = (t > 0) & (t % c["interval"] == 0)
    is_early_enough = (t < c["horizon_limit"])
    action = np.where(due & is_early_enough & top(score, c["count"]), 1, 0)

    # Repair if detected, but only if there is enough time left to justify the cost
    # The horizon_limit prevents the high-cost repairs in the final steps (tail cost)
    detected = (assets["last_outcome"] == 1)
    action = np.where(detected & is_early_enough, 2, action)

    # Priority is the failure probability to ensure critical components are handled first
    return action, pf
