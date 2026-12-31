PARAMS = {
    # name: (value, low, high, scale)
    "repair_risk": (0.000578, 1e-05,  0.05, "log"),
    "m_repair":    (5,        0,      10,   "int"),
    "inspect_pf":  (0.00088,  0.0001, 0.2,  "log"),
    "m_inspect":   (9,        0,      10,   "int"),
    "recency":     (0.94,     0.0,    1.0,  "linear"),
    "ins_end_w":   (0.738,    0.0,    2.0,  "linear"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    risk = assets["importance"] * pf
    # repair only components that gave a detection and carry enough risk
    detected = assets["last_outcome"] == 1
    repair = top(risk, c["m_repair"], detected & (risk > c["repair_risk"]))
    # inspect risky components with a tapered threshold near the horizon end
    stale = assets["steps_since_inspection"]
    score = risk * (1 + c["recency"] * stale)
    frac = system["steps_left"] / system["horizon"]
    ins_thr = c["inspect_pf"] / (frac ** c["ins_end_w"])
    inspect = top(score, c["m_inspect"], (~repair) & (pf > ins_thr))
    action = np.where(repair, 2, np.where(inspect, 1, 0))
    return action, pf
