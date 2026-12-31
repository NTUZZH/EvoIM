PARAMS = {
    # name: (value, low, high, scale)
    "tau_ins":    (0.00247, 1e-06, 0.5, "log"),
    "tau_rep":    (0.033,   1e-06, 0.5, "log"),
    "time_limit": (25,      0,     30,  "int"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    detected = assets["last_outcome"] == 1

    # Base action: Inspect if pf exceeds threshold before time limit
    action = np.where((pf > c["tau_ins"]) & (t < c["time_limit"]), 1, 0)

    # Repair if detection occurs and pf is high enough to justify the cost
    # Using pf > tau_rep to avoid unnecessary repairs on low-probability failures
    action = np.where(detected & (pf > c["tau_rep"]), 2, action)

    return action, pf
