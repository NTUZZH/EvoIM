PARAMS = {
    # name: (value, low, high, scale)
    "rep_thr":  (0.0229, 0.0001, 0.3,  "log"),
    "insp_thr": (0.0163, 0.0001, 0.1,  "log"),
    "count":    (9,      1,      10,   "int"),
    "gap":      (0,      0,      10,   "int"),
    "h_ins":    (15.5,   1.0,    30.0, "linear"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    score = pf * assets["importance"]
    repair = (assets["last_outcome"] == 1) & (pf > c["rep_thr"])
    horizon_value = np.minimum(system["steps_left"], c["h_ins"])
    recent = (assets["last_outcome"] == 0) & (assets["steps_since_inspection"] < c["gap"])
    cand = (pf * horizon_value > c["insp_thr"]) & ~repair & ~recent
    insp = top(score, c["count"], cand)
    action = 2 * repair + insp
    return action, pf
