PARAMS = {
    # name: (value, low, high, scale)
    "tau_ins":    (2.19e-05, 1e-05, 0.1,   "log"),
    "min_pf_rep": (7.63e-05, 1e-06, 0.5,   "log"),
    "lvl1_mult":  (98.7,     1.0,   100.0, "linear"),
    "time_limit": (16,       1,     20,    "int"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    last_outcome = assets["last_outcome"]
    level = assets["level"]

    # Calculate thresholds
    lvl_adj = np.where(level == 1, c["lvl1_mult"], 1.0)
    threshold = c["tau_ins"] * lvl_adj

    # Action logic: repair if detected and pf is high enough
    # Inspect if pf is above threshold and we have time left
    rep_mask = (last_outcome == 1) & (pf > c["min_pf_rep"])
    ins_mask = (pf > threshold) & (t < c["time_limit"])

    # Priority logic: Action 2 (Repair) > Action 1 (Inspect) > Action 0 (No Action)
    action = np.zeros(pf.shape)
    action = np.where(rep_mask, 2, action)
    action = np.where(ins_mask & (action == 0), 1, action)

    return action, pf
