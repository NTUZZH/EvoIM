# raw fields, Sonnet, seed 1, best rule c0099, population objective 1.0354, mean normalized cost on the 50 test systems 1.0927
PARAMS = {
    # name: (value, low, high, scale)
    "tau_ins": (2.45,    0.05,   40.0, "log"),
    "floor":   (0.00208, 0.0001, 1.0,  "log"),
    "load_w":  (9.85,    0.01,   12.0, "log"),
    "look":    (6.31,    1.0,    30.0, "log"),
    "pf_w":    (0.0784,  0.0005, 0.5,  "log"),
    "g_age":   (0.0135,  0.0,    1.5,  "linear"),
    "rep":     (1.08,    0.2,    5.0,  "log"),
    "kappa":   (2.41,    0.05,   5.0,  "log"),
    "opp_ins": (0.683,   0.02,   1.0,  "log"),
    "opp_rep": (0.984,   0.1,    1.0,  "log"),
    "e_ins":   (4,       0,      12,   "int"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    left = system["steps_left"]
    tol = system["tolerated"]
    # value at stake: redundancy-aware weight for k-out-of-n, importance for turbines
    load = system["n"] / (system["units"] * (tol + 1))
    floor = c["floor"] * np.sqrt(load) * np.exp(c["load_w"] * system_sum(pf) / (1 + tol))
    weight = np.maximum(assets["importance"], np.minimum(floor, 1) * np.minimum(tol, 1))
    growth = np.maximum(assets["pf_next"] - pf, 0)
    stake = assets["cost_failure"] * weight * (c["pf_w"] * pf + growth) * np.minimum(left, c["look"])
    age = np.minimum(assets["steps_since_inspection"], assets["steps_since_repair"])
    worth = stake / (c["rep"] * assets["cost_repair"])
    score = stake * (1 + age) ** c["g_age"] / assets["cost_inspect"]
    late_ok = left > c["e_ins"]
    repair = worth > 1
    inspect = (score > c["tau_ins"]) & ~repair & late_ok
    # work that needs a paid visit: every inspection, repairs except wind level 0
    needs = (assets["level"] == 1) | (tol > 0)
    gain_rep = np.where(repair & needs, stake - c["rep"] * assets["cost_repair"], 0)
    gain_ins = np.where(inspect, (score - c["tau_ins"]) * assets["cost_inspect"], 0)
    pooled = system_sum(gain_rep + gain_ins)
    opened = pooled > c["kappa"] * system["campaign_price"]
    repair = repair & (opened | ~needs)
    inspect = inspect & opened
    # once the campaign is paid, take along near candidates
    paid = opened & system["campaign_cost"]
    repair = repair | (paid & (worth > c["opp_rep"]))
    join = paid & (score > c["tau_ins"] * c["opp_ins"]) & late_ok
    inspect = (inspect | join) & ~repair
    action = np.where(repair, REPAIR, np.where(inspect, INSPECT, NO_ACTION))
    return action, pf
