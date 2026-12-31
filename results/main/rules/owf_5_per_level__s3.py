PARAMS = {
    # name: (value, low, high, scale)
    "tau_ins":      (0.000261, 1e-06,  0.5,  "log"),
    "tau_rep":      (0.000794, 0.0001, 0.5,  "log"),
    "imp_weight":   (2.66,     1.0,    50.0, "linear"),
    "time_factor":  (0.865,    0.5,    2.0,  "linear"),
    "lvl0_boost":   (1.06,     1.0,    3.0,  "linear"),
    "min_rep_time": (0.00269,  0.0,    1.0,  "linear"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    pf_next = assets["pf_next"]
    detected = assets["last_outcome"] == 1
    lvl0_mask = (assets["level"] == 0).astype(float)

    # Risk growth is the delta in failure probability
    risk_growth = np.maximum(0, pf_next - pf)

    # Score based on risk growth and importance
    importance_factor = 1.0 + assets["importance"] * c["imp_weight"] * lvl0_mask * c["lvl0_boost"]
    time_left_ratio = (system["steps_left"] / system["horizon"])
    score = (risk_growth * importance_factor * time_left_ratio) / (assets["cost_inspect"] * c["time_factor"])

    action = np.where(score > c["tau_ins"], 1, 0)

    # Repair condition: detected and significant failure probability
    rep_cond = detected & (pf > c["tau_rep"]) & (time_left_ratio > c["min_rep_time"])
    action = np.where(rep_cond, 2, action)

    # Level 2 components cannot be acted on
    action = np.where(assets["level"] < 2, action, 0)

    return action, pf
