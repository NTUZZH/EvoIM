PARAMS = {
    # name: (value, low, high, scale)
    "tau_ins": (0.0154, 0.0001, 0.5, "log"),
    "tau_rep": (0.0192, 0.001,  0.9, "log"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    importance = assets["importance"]
    detected = (assets["last_outcome"] == 1)

    # Simple score: importance-weighted probability
    # Using a small fixed constant for importance weighting to maintain behavior
    score_ins = pf + (importance * 1.0)
    action = np.where(score_ins > c["tau_ins"], 1, 0)

    # Repair if detected and pf is above threshold
    # This logic is kept simple to minimize complexity while addressing the repair cost
    action = np.where(detected & (pf > c["tau_rep"]), 2, action)

    return action, pf
