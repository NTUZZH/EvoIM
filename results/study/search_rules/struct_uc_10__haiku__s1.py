PARAMS = {
    # name: (value, low, high, scale)
    "tau_rep": (0.0353,  1e-06,  0.5,  "log"),
    "tau_hi":  (0.00109, 1e-05,  0.5,  "log"),
    "m_ins":   (6,       1,      10,   "int"),
    "thr_i":   (0.00903, 0.0001, 10.0, "log"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    detected = assets["last_outcome"] == 1
    # repair detected components whose pf is still above the repair threshold
    repair = detected & (pf > c["tau_rep"])
    # inspect high-pf or detected components inside the exposure gate, never the repaired ones
    wanted = (pf * system["steps_left"] > c["thr_i"]) & ((pf > c["tau_hi"]) | detected) & ~repair
    inspect = top(pf, c["m_ins"], mask=wanted)
    # repair (2) and inspect (1) are disjoint, so the sum encodes the action without branches
    action = 2 * repair + inspect
    return action, pf
