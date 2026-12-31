# raw fields, Sonnet, seed 3, short rule c0100, population objective 1.0409, mean normalized cost on the 50 test systems 1.1476
PARAMS = {
    # name: (value, low, high, scale)
    "lead":    (11.6,   0.0,   14.0,  "linear"),
    "kw":      (0.0355, 0.001, 3.0,   "log"),
    "tau_rep": (1.7,    0.02,  30.0,  "log"),
    "det":     (0.535,  0.3,   20.0,  "log"),
    "h_ins":   (1.28,   0.2,   1.3,   "linear"),
    "tau_ins": (2.27,   0.02,  200.0, "log"),
    "gate":    (2.94,   0.02,  50.0,  "log"),
    "tail":    (6.54,   1.0,   15.0,  "log"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    pf_next = assets["pf_next"]
    F = assets["cost_failure"]
    c_rep = assets["cost_repair"]
    c_ins = assets["cost_inspect"]
    tol = np.maximum(system["tolerated"], 1)
    ahead = np.minimum(pf + c["lead"] * (pf_next - pf), 1)

    # anticipated importance: rises as the expected failures approach the tolerated number
    x = np.minimum(system_sum(ahead) / tol, 1)
    peak = (x * np.exp(1 - x)) ** tol / np.sqrt(tol)
    imp = np.maximum(assets["importance"], np.minimum(c["kw"] * peak, 1))
    # actions lose value near the end of the horizon
    weight = imp * np.minimum(system["steps_left"] / c["tail"], 1)

    # value ratios: a value above 1 justifies the action
    boost = c["det"] ** (assets["last_outcome"] == 1)
    r_rep = boost * weight * ahead * F / (c_rep * c["tau_rep"])
    crowd = system["n"] / (system["units"] * (system["tolerated"] + 1))
    r_ins = weight * pf_next * (F / c_ins) ** c["h_ins"] / (c["tau_ins"] * np.sqrt(crowd))

    want_rep = r_rep > 1
    want_ins = (r_ins > 1) & ~want_rep
    # repairs of level 0 in a wind turbine do not pay the campaign
    free = (assets["level"] == 0) & (system["tolerated"] == 0)
    # open the campaign only when the total surplus of the candidates covers it
    surplus = c_rep * np.maximum(r_rep - 1, 0) * ~free + c_ins * np.maximum(r_ins - 1, 0) * want_ins
    active = system_sum(surplus) > c["gate"] * system["campaign_price"]

    repair = want_rep & (active | free)
    inspect = want_ins & active
    action = np.where(repair, REPAIR, inspect * INSPECT)
    return action, pf
