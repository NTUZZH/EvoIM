PARAMS = {
    # name: (value, low, high, scale)
    "tau_ins": (0.00104, 1e-06,  0.1, "log"),
    "tau_rep": (0.0369,  1e-06,  0.5, "log"),
    "tau_big": (0.2,     0.0001, 0.5, "log"),
    "end":     (4,       0,      10,  "int"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    detected = assets["last_outcome"] == 1
    # repair a detected component with notable pf, or any component with very high pf
    rep = (detected & (pf > c["tau_rep"])) | (pf > c["tau_big"])
    # inspect when pf is above threshold and the horizon is still open, never on a repaired component
    open_horizon = system["steps_left"] > c["end"]
    ins = (pf > c["tau_ins"]) & open_horizon & (~rep)
    # codes: 2 = REPAIR, 1 = INSPECT, 0 = NO_ACTION (rep and ins are mutually exclusive)
    action = 2 * rep + ins
    return action, pf
