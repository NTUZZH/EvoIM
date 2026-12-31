PARAMS = {
    # name: (value, low, high, scale)
    "tau_ins":  (0.00104, 1e-06,  0.1, "log"),
    "tau_rep":  (0.0298,  0.0001, 0.5, "log"),
    "max_insp": (8,       0,      10,  "int"),
    "min_left": (4,       0,      15,  "int"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    score = pf * assets["importance"]
    detected = assets["last_outcome"] == 1
    repair = detected & (pf > c["tau_rep"])
    cand = (pf > c["tau_ins"]) & (system["steps_left"] > c["min_left"]) & ~repair
    inspect = top(score, c["max_insp"], mask=cand)
    action = 2 * repair + inspect
    return action, pf
