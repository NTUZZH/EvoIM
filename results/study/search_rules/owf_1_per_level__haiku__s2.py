PARAMS = {
    # name: (value, low, high, scale)
    "tau_ins0":    (2.21e-05, 1e-06, 0.1, "log"),
    "tau_ins1":    (0.0043,   1e-06, 0.1, "log"),
    "horizon_cut": (3,        0,     10,  "int"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    tau_ins = np.where(assets["level"] == 0, c["tau_ins0"], c["tau_ins1"])
    can_act = system["steps_left"] > c["horizon_cut"]
    detected = assets["last_outcome"] == 1
    inspect = (pf > tau_ins) & can_act & (~detected)
    repair = detected & can_act
    action = inspect * 1 + repair * 2
    return action, pf
