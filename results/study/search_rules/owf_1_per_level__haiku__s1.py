PARAMS = {
    # name: (value, low, high, scale)
    "w_rep":    (0.0261,   0.001,  1000.0, "log"),
    "gap_rep":  (2,        1,      10,     "int"),
    "det_rep":  (0.00165,  0.0005, 0.2,    "log"),
    "gap0":     (1,        1,      10,     "int"),
    "dgap":     (8,        0,      20,     "int"),
    "insp_thr": (0.000125, 0.0001, 0.2,    "log"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    left = system["steps_left"]
    detected = assets["last_outcome"] == 1
    # expected risk saved per unit of repair cost, plus a detection-driven term
    value = c["w_rep"] * assets["importance"] * assets["pf_next"] / assets["cost_repair"]
    score = left * (value + detected * pf / c["det_rep"])
    ready = assets["steps_since_repair"] >= c["gap_rep"]
    want = (score >= 1) & ready & (left > 1)
    # inspection when due and the failure probability per unit of inspection cost is high enough
    gap = c["gap0"] + assets["level"] * c["dgap"]
    due = assets["steps_since_inspection"] >= gap
    insp = due & ~want & (assets["pf_next"] / assets["cost_inspect"] >= c["insp_thr"]) & (left > 1)
    action = 2 * want + insp
    return action, pf
