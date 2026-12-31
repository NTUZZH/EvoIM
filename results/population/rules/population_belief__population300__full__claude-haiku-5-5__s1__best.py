# no prices, Haiku, seed 1, best rule c0280, population objective 1.1804, mean normalized cost on the 50 test systems 1.2913
PARAMS = {
    # name: (value, low, high, scale)
    "rep_abs": (0.00399,  1e-07, 100.0, "log"),
    "rep_rel": (0.174,    0.05,  1.0,   "linear"),
    "ins_rel": (0.174,    0.01,  1.0,   "linear"),
    "w1":      (0.0121,   0.01,  10.0,  "log"),
    "eps":     (1.44e-07, 1e-15, 1e-06, "log"),
    "sysgate": (0.00386,  1e-07, 100.0, "log"),
    "m_rep":   (40,       1,     100,   "int"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    weight = c["w1"] ** assets["level"]
    score = weight * assets["importance"] * pf * system["steps_left"]
    top_s = system_max(score)
    rel = score / (top_s + c["eps"])
    active = system_sum(score) > c["sysgate"]
    want_rep = active & (score > c["rep_abs"]) & (rel > c["rep_rel"])
    rep = top(score, c["m_rep"], want_rep)
    ins = active & (rel > c["ins_rel"]) & ~rep
    act = 2 * rep + ins
    return act, pf
