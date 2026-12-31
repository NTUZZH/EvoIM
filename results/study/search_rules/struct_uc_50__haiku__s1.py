PARAMS = {
    # name: (value, low, high, scale)
    "thr_ins": (0.00212, 1e-05,  0.05, "log"),
    "thr_rep": (0.0434,  0.0005, 0.3,  "log"),
    "m_ins":   (34,      0,      50,   "int"),
    "late":    (4,       0,      30,   "int"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    # expected remaining weighted risk of each component
    score = pf * assets["importance"] * system["steps_left"]
    # repair when pf is high; repaired components are never inspected in the same step
    rep = pf > c["thr_rep"]
    # candidates: material pf, not repaired, not in the last steps
    cand = (~rep) & (pf > c["thr_ins"]) & (system["steps_left"] > c["late"])
    # inspect the m highest-risk candidates of each system
    chosen = top(score, c["m_ins"], cand)
    # chosen and rep are disjoint, so the sum gives NO_ACTION, INSPECT or REPAIR
    action = 1 * chosen + 2 * rep
    return action, pf
