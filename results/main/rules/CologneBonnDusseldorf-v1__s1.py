PARAMS = {
    # name: (value, low, high, scale)
    "num1":        (2,     1,   5,    "int"),
    "ins_freq":    (36,    1,   50,   "int"),
    "rep_thresh":  (4,     1,   4,    "int"),
    "repl_thresh": (2,     1,   4,    "int"),
    "top_k":       (20,    1,   178,  "int"),
    "prio_weight": (5,     1,   100,  "int"),
    "traffic_w":   (5.97,  0.1, 10.0, "linear"),
    "len_penalty": (0.321, 0.0, 1.0,  "linear"),
}

def policy(assets, system, t, memory, c):
    obs = assets["obs"]
    pf = assets["pf"]
    length = assets["length"]
    traffic = assets["traffic"]
    cond_mean = assets["cond_mean"]

    # Forced replacement logic
    mem_obs = memory.get("prev_obs", np.full(pf.shape, -1))
    forced = (obs == c["num1"]) & (mem_obs == c["num1"])
    memory["prev_obs"] = obs.copy()

    # Actions
    action = np.where(t % c["ins_freq"] == 0, 1, 0)
    action = np.where(obs >= c["rep_thresh"], 2, action)
    action = np.where(obs >= c["repl_thresh"], c["num1"], action)
    action = np.where(forced, c["num1"], action)

    # Priority logic: Integrated traffic and length to minimize travel time cost
    priority = (cond_mean + pf * c["prio_weight"]) * (traffic * c["traffic_w"])
    priority = priority - (length * c["len_penalty"])

    # Ensure critical actions are prioritized
    priority = np.where(obs >= c["rep_thresh"], priority * c["num1"], priority)

    chosen = top(priority, c["top_k"]) | (system["steps_until_renewal"] <= 1)
    action = np.where(chosen, action, 0)

    return action, priority
