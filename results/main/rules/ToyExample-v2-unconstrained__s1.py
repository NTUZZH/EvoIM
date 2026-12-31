PARAMS = {
    # name: (value, low, high, scale)
    "tau_ins": (0.0742, 0.0, 1.0, "linear"),
    "tau_rep": (0.38,   0.0, 1.0, "linear"),
}

def policy(assets, system, t, memory, c):
    condition = assets["cond_mean"]
    # Use a higher threshold for repair to avoid the "over-represented" high repair count in the tail
    action = np.where(condition > c["tau_rep"], 2, np.where(condition > c["tau_ins"], 1, 0))
    return action, condition
