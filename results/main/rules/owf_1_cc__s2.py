PARAMS = {
    # name: (value, low, high, scale)
    "num1":           (4,      1,    15,  "int"),
    "num2":           (14,     1,    48,  "int"),
    "risk_threshold": (0.0664, 0.01, 0.1, "linear"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    # Level 0 is index 0, Level 1 is index 1.
    # Only levels 0 and 1 are actionable (n=2).
    due = (t > 0) and (t % c["num1"] == 0)

    # Base action: Inspect periodically for high pf components
    action = np.where(due & top(pf, 2), 1, 0)

    # Repair if a failure was detected in the previous step
    action = np.where(assets["last_outcome"] == 1, 2, action)

    # Proactive repair for high risk levels to reduce risk cost
    action = np.where((pf > c["risk_threshold"]) & (assets["level"] < 2), 2, action)

    # Prevent expensive repairs in the final steps to avoid tail costs
    action = np.where(t > c["num2"], 0, action)

    return action, pf
