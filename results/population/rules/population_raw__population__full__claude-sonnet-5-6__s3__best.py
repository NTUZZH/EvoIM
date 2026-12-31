# raw fields, Sonnet, seed 3, best rule c0082, population objective 1.0357, mean normalized cost on the 50 test systems 1.0801
PARAMS = {
    # name: (value, low, high, scale)
    "lead":    (8.7,   0.0,   14.0,  "linear"),
    "kw":      (0.028, 0.001, 3.0,   "log"),
    "b_rep":   (1.04,  0.6,   1.3,   "linear"),
    "tau_rep": (1.9,   0.02,  30.0,  "log"),
    "det":     (0.75,  0.1,   20.0,  "log"),
    "h_ins":   (1.25,  0.2,   1.4,   "linear"),
    "tau_ins": (1.3,   0.01,  200.0, "log"),
    "g_crowd": (0.45,  -0.5,  1.5,   "linear"),
    "q":       (0.25,  0.0,   1.5,   "linear"),
    "join":    (0.85,  0.02,  1.0,   "log"),
    "gate":    (3.5,   0.02,  50.0,  "log"),
    "tail":    (5.5,   0.5,   15.0,  "log"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    pf_next = assets["pf_next"]
    F = assets["cost_failure"]
    c_rep = assets["cost_repair"]
    c_ins = assets["cost_inspect"]
    tol = system["tolerated"]
    left = system["steps_left"]
    # failure probability some steps ahead, extrapolated from its current growth
    ahead = np.minimum(pf + c["lead"] * np.maximum(pf_next - pf, 0), 1)
    imp = np.maximum(assets["importance"], 0)

    # redundant system: importance that the accumulating failures will produce
    if tol > 0:
        x = np.minimum(system_sum(ahead) / tol, 1)
        peak = (x * np.exp(1 - x)) ** tol / np.sqrt(tol)
        imp = np.maximum(imp, c["kw"] * peak)

    # repair: value ratio, 1 or more justifies it on its own
    detected = assets["last_outcome"] == 1
    boost = np.where(detected, c["det"], 1)
    w_rep = imp * np.minimum(left / c["tail"], 1)
    r_rep = boost * w_rep * ahead * (F / c_rep) ** c["b_rep"] / c["tau_rep"]

    # inspection: its outcome is used only from the next step on
    w_ins = imp * np.minimum((left - 1) / c["tail"], 1)
    crowd = system["n"] / (system["units"] * (tol + 1))
    informative = np.maximum(assets["p_detect"], pf * 0.5) ** c["q"]
    r_ins = w_ins * pf_next * informative * (F / c_ins) ** c["h_ins"] / (c["tau_ins"] * crowd ** c["g_crowd"])

    repair = r_rep > 1
    inspect = ~repair & (r_ins > 1)

    if system["campaign_cost"]:
        join_rep = c["join"] ** 0.5
        # repairs of level 0 in a wind turbine do not pay the campaign
        free = (assets["level"] == 0) & (tol == 0)
        # pooled surplus of all candidates above the joining threshold, in money
        v_rep = np.where(free, 0, c_rep * np.maximum(r_rep - join_rep, 0))
        v_ins = np.where(r_rep > join_rep, 0, c_ins * np.maximum(r_ins - c["join"], 0))
        active = system_sum(v_rep + v_ins) > c["gate"] * system["campaign_price"]
        repair = np.where(active, r_rep > join_rep, repair & free)
        inspect = active & ~repair & (r_ins > c["join"])

    action = np.where(repair, REPAIR, np.where(inspect, INSPECT, NO_ACTION))
    return action, pf
