PARAMS = {
    # name: (value, low, high, scale)
    "num1":       (9,      1,   10,  "int"),
    "num2":       (2,      1,   12,  "int"),
    "tau_ins":    (0.0888, 0.0, 1.0, "linear"),
    "tau_rep":    (0.77,   0.0, 4.0, "linear"),
    "tau_maj":    (3.71,   0.0, 4.0, "linear"),
    "tau_rel":    (2.64,   0.0, 4.0, "linear"),
    "obs_weight": (0.222,  0.0, 1.0, "linear"),
}

def policy(assets, system, t, memory, c):
    obs = assets["obs"]
    cond = assets["cond_mean"]
    state = (cond * (1.0 - c["obs_weight"])) + (obs * c["obs_weight"])
    prev_obs = memory.get("obs_prev", np.full(obs.shape, -1))
    memory["obs_prev"] = obs.copy()

    action = np.zeros_like(obs)
    action = np.where(state > c["tau_ins"], 1, action)
    action = np.where(state > c["tau_rep"], 2, action)
    action = np.where(state > c["tau_maj"], c["num1"], action)
    action = np.where(state > c["tau_rel"], c["num2"], action)

    forced = (obs == c["num2"]) & (prev_obs == c["num2"])
    action = np.where(forced, c["num2"], action)

    return action, state
