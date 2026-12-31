PARAMS = {
    # name: (value, low, high, scale)
    "num1":    (10,     1,   12,  "int"),
    "num2":    (3,      1,   10,  "int"),
    "tau_ins": (0.0733, 0.0, 1.0, "linear"),
    "tau_rep": (0.435,  0.0, 1.0, "linear"),
    "tau_maj": (0.779,  0.0, 1.0, "linear"),
}

def policy(assets, system, t, memory, c):
    cond = assets["cond_mean"]
    obs_prev = memory.get("obs", np.zeros_like(assets["obs"]))
    forced = (assets["obs"] == c["num1"]) & (obs_prev == c["num1"])

    action = np.where(cond > c["tau_ins"], 1, 0)
    action = np.where(cond > c["tau_rep"], 2, action)
    action = np.where(cond > c["tau_maj"], c["num2"], action)
    action = np.where(forced, c["num1"], action)

    return action, cond
