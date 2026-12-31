PARAMS = {
    # name: (value, low, high, scale)
    "end_margin": (3,        0,     20,  "int"),
    "insp":       (1.48e-05, 1e-05, 0.5, "log"),
    "rep_pf":     (0.498,    0.001, 0.9, "log"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    late = system["steps_left"] > c["end_margin"]
    # inspection threshold scales with the fourth power of the inspection cost
    ci2 = assets["cost_inspect"] * assets["cost_inspect"]
    thr = c["insp"] * ci2 * ci2
    # repair on a detection that also clears the threshold, or on high current damage
    det = (assets["last_outcome"] == 1) & (pf > thr)
    want_rep = (det | (pf > c["rep_pf"])) & late
    insp = (pf > thr) & late & ~want_rep
    action = 2 * want_rep + insp
    return action, pf
