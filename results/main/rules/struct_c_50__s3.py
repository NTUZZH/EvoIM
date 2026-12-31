PARAMS = {
    # name: (value, low, high, scale)
    "tau_ins":     (4.5e-06, 1e-06, 0.5,  "log"),
    "tau_rep":     (0.0418,  1e-06, 0.5,  "log"),
    "imp_weight":  (0.8,     0.0,   10.0, "linear"),
    "time_weight": (0.5,     0.0,   2.0,  "linear"),
    "ins_penalty": (0.2,     0.0,   1.0,  "linear"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    importance = assets["importance"]
    detected = assets["last_outcome"] == 1
    steps_since_ins = assets["steps_since_inspection"]

    # Score reduced by lowering weights and adding a penalty for components inspected recently
    # This limits unnecessary inspections while focusing on high-importance/high-risk components
    score = pf * importance * c["imp_weight"] * (system["steps_left"] / system["horizon"]) * c["time_weight"]
    score = score / (1.0 + (1.0 / (steps_since_ins + 1.0)) * c["ins_penalty"])

    action = np.where(score > c["tau_ins"], 1, 0)
    action = np.where(detected & (pf > c["tau_rep"]), 2, action)

    return action, pf
