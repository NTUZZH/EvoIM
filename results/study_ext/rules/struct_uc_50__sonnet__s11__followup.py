PARAMS = {
    # name: (value, low, high, scale)
    "tau_ins":   (0.000333, 1e-06, 0.05, "log"),
    "tau_rep":   (0.00714,  1e-05, 0.5,  "log"),
    "imp_floor": (0.146,    0.001, 1.0,  "log"),
    "ins_stop":  (5,        0,     10,   "int"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    detected = assets["last_outcome"] == 1
    # failure probability weighted by system relevance, with a floor for the early phase
    score = pf * (assets["importance"] + c["imp_floor"])
    # routine inspections stop near the end; a detection is always checked again
    due = detected | (system["steps_left"] > c["ins_stop"])
    inspect = due & (score > c["tau_ins"])
    action = np.where(inspect, INSPECT, NO_ACTION)
    # repair only after a detection on a sufficiently relevant component
    action = np.where(detected & (score > c["tau_rep"]), REPAIR, action)
    return action, pf
