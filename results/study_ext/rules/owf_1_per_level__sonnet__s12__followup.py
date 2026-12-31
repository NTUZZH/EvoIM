PARAMS = {
    # name: (value, low, high, scale)
    "tau_ins": (0.0002, 1e-06, 0.05,  "log"),
    "k_ins":   (9.0,    0.05,  100.0, "log"),
    "tau_rep": (0.0005, 1e-06, 0.1,   "log"),
    "mix":     (0.2,    0.005, 3.0,   "log"),
    "window":  (6.0,    1.0,   20.0,  "linear"),
    "gap":     (3,      1,     8,     "int"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    level = assets["level"]
    detected = assets["last_outcome"] == 1

    # the benefit of an action fades quadratically when few steps remain
    share = np.minimum(system["steps_left"] / c["window"], 1)

    # risk that an action can still avoid: coming growth plus a part of the present failure probability
    value = assets["importance"] * (assets["pf_next"] - pf + c["mix"] * pf) * share * share

    # level 1 is inspected at a spacing and at a higher threshold; a detection asks for a new look at once
    age = np.minimum(assets["steps_since_inspection"], assets["steps_since_repair"])
    due = (age >= c["gap"] * level) | detected
    inspect = due & (value > c["tau_ins"] * (1 + c["k_ins"] * level))

    confirmed = detected & (value > c["tau_rep"])
    action = np.where(confirmed, REPAIR, inspect * INSPECT)
    return action, pf
