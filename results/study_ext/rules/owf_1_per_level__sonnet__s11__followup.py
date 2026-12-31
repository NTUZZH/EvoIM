PARAMS = {
    # name: (value, low, high, scale)
    "tau_ins0":  (0.00133,  0.0001, 0.3,  "log"),
    "tau_ins1":  (0.00876,  0.0001, 0.3,  "log"),
    "cap":       (8,        2,      20,   "int"),
    "pf_repair": (0.13,     0.002,  0.5,  "log"),
    "stop":      (1,        0,      8,    "int"),
    "haz":       (0.000146, 0.0001, 0.05, "log"),
    "cm_det":    (0.521,    0.0,    0.8,  "linear"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    # number of future steps in which an action can still pay off
    w = np.clip(system["steps_left"] - c["stop"], 0, c["cap"])
    tau = np.where(assets["level"] == 0, c["tau_ins0"], c["tau_ins1"])
    exposure = assets["importance"] * assets["pf_next"] * w
    action = np.where(exposure > tau * assets["cost_inspect"], INSPECT, NO_ACTION)
    active = system["steps_left"] > c["stop"]
    # expected increase of the turbine failure probability if nothing is done now
    hazard = assets["importance"] * (assets["pf_next"] - pf)
    # a detection leads to a repair only if the updated damage estimate supports it
    confirmed = (assets["last_outcome"] == 1) & (assets["cond_mean"] > c["cm_det"])
    risky = hazard > c["haz"] * assets["cost_repair"]
    repair = confirmed | risky | (pf > c["pf_repair"])
    action = np.where(repair & active, REPAIR, action)
    return action, pf
