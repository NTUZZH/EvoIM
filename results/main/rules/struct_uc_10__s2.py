PARAMS = {
    # name: (value, low, high, scale)
    "num1":      (0.147,   0.02,  2.0,  "log"),
    "tau_ins":   (0.00113, 0.001, 0.1,  "log"),
    "tau_rep":   (0.0242,  0.01,  0.5,  "log"),
    "max_rep":   (5,       1,     5,    "int"),
    "risk_mult": (2.0,     0.0,   10.0, "linear"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    imp = assets["importance"]
    detected = assets["last_outcome"] == 1

    # Use a more conservative inspection threshold to reduce inspection costs
    # The threshold is influenced by the component's importance and system risk
    dynamic_thresh = c["tau_ins"] * (1.0 + imp * c["risk_mult"] + system["pf_sys"] * c["risk_mult"])

    # Only inspect if pf is significantly above threshold and there is time left
    time_ratio = system["steps_left"] / system["horizon"]
    ins_cond = (pf > dynamic_thresh) & (time_ratio > c["num1"])
    action = np.where(ins_cond, 1, 0)

    # Repair logic: Only repair if detected and pf is high
    # Limit max_rep to 2 to prevent multiple repairs in one step (identified in tail)
    is_rep_eligible = detected & (pf > c["tau_rep"])
    rep_score = imp * pf
    is_top_rep = top(rep_score, c["max_rep"], mask=is_rep_eligible)

    # Repair overrides inspection
    action = np.where(is_rep_eligible & is_top_rep, 2, action)

    return action, pf
