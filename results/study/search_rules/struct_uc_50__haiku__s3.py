PARAMS = {
    # name: (value, low, high, scale)
    "m_rep":   (16,      1,      20,   "int"),
    "thr_rep": (0.0349,  0.001,  0.1,  "log"),
    "m_ins":   (23,      0,      50,   "int"),
    "thr_ins": (0.00187, 0.0001, 0.05, "log"),
    "end":     (5,       0,      30,   "int"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    repair = top(pf, c["m_rep"], pf > c["thr_rep"])
    detected = assets["last_outcome"] == 1
    active = system["steps_left"] > c["end"]
    inspect = top(pf, c["m_ins"], (pf > c["thr_ins"]) & ~repair & (active | detected))
    action = 2 * repair + inspect
    return action, pf
