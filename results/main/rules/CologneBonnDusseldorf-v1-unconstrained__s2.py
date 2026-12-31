PARAMS = {
    # name: (value, low, high, scale)
    "tau_ins": (0.0635, 0.0, 1.0, "linear"),
    "tau_rep": (0.0484, 0.0, 1.0, "linear"),
    "tau_maj": (0.842,  0.0, 1.0, "linear"),
    "tau_rel": (0.404,  0.0, 1.0, "linear"),
    "num1":    (3,      1,   4,   "int"),
    "num2":    (2,      1,   4,   "int"),
}

def policy(assets, system, t, memory, c):
    condition = assets["cond_mean"]
    observed = assets["obs"]
    prev_obs = memory.get("prev_obs", np.zeros_like(observed))

    # Start with inspection for moderate condition
    action = np.where(condition > c["tau_ins"], 1, 0)

    # Use Major Repair instead of Minor Repair for high condition to avoid over-repairing
    # or to handle high degradation more effectively.
    action = np.where((condition > c["tau_maj"]) & (observed >= c["num1"]), c["num1"], action)

    # Minor repair for moderate-high condition
    action = np.where((condition > c["tau_rep"]) & (condition <= c["tau_maj"]) & (observed >= c["num1"]), 2, action)

    # Forced replacement logic
    forced = (observed == c["num2"]) & (prev_obs == c["num2"])
    action = np.where((condition > c["tau_rel"]) | forced, c["num2"], action)

    memory["prev_obs"] = observed
    return action, condition
