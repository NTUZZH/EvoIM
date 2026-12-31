PARAMS = {
    # name: (value, low, high, scale)
    "tau_ins":  (3.81e-05, 1e-05, 0.1, "log"),
    "cost_exp": (2.75,     0.0,   3.0, "linear"),
    "time_exp": (1.42,     0.0,   4.0, "linear"),
    "rep_cond": (0.0049,   0.002, 0.3, "log"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    active = system["steps_left"] > 1
    late = system["horizon"] / system["steps_left"]

    # repair after a detection when the expected damage is high enough for the repair cost
    bar = c["rep_cond"] * np.sqrt(assets["cost_repair"])
    repair = (assets["last_outcome"] == 1) & (assets["cond_mean"] > bar) & active

    # inspect when the weighted risk exceeds a threshold that grows with cost and towards the end
    risk = assets["pf_next"] * assets["importance"]
    threshold = c["tau_ins"] * assets["cost_inspect"] ** c["cost_exp"] * late ** c["time_exp"]
    inspect = (risk > threshold) & active

    action = np.where(repair, REPAIR, np.where(inspect, INSPECT, NO_ACTION))
    return action, pf
