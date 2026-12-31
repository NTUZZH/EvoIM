PARAMS = {
    # name: (value, low, high, scale)
    "tau_rep":  (4.3e-05,  1e-06, 0.5,  "log"),
    "end_left": (1,        1,     5,    "int"),
    "tau_ins":  (0.1,      1e-07, 0.5,  "log"),
    "m_camp":   (7,        1,     10,   "int"),
    "m_ins":    (10,       1,     10,   "int"),
    "tau_urg":  (1.53e-05, 1e-05, 10.0, "log"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    value = pf * assets["importance"] * system["steps_left"]
    detected = assets["last_outcome"] == 1
    # repair detected damage when risk is above a cost-scaled threshold and enough horizon remains
    rep = detected & (pf > c["tau_rep"] * assets["cost_repair"]) & (system["steps_left"] > c["end_left"])
    # inspection candidates: next-step failure probability above threshold
    cand = (assets["pf_next"] > c["tau_ins"]) & ~rep
    # campaign opens with enough candidates per system or when any value is urgent
    camp = (system_sum(cand) >= c["m_camp"]) | (system_max(value) > c["tau_urg"])
    # once open, inspect the highest-value candidates and all level-0 components
    insp = top(value, c["m_ins"], mask=~rep & camp & (cand | (assets["level"] == 0)))
    action = np.where(insp, INSPECT, NO_ACTION)
    action = np.where(rep, REPAIR, action)
    return action, pf
