PARAMS = {
    # name: (value, low, high, scale)
    "tau_ins":    (0.00247, 0.0001, 0.5,  "log"),
    "tau_rep":    (0.033,   0.0001, 0.5,  "log"),
    "time_limit": (24.4,    0.0,    30.0, "linear"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    detected = (assets["last_outcome"] == 1).astype(np.float64)

    # Repair logic:
    # 1. If detected and above a threshold.
    # 2. If pf is very high (over 0.5), treat as failed and repair.
    rep_cond = (detected > 0) & (pf > c["tau_rep"])
    rep_cond = np.where(pf > 0.5, True, rep_cond)

    # Inspection logic:
    # Inspect if pf exceeds threshold and we are before the time limit.
    ins_cond = (pf > c["tau_ins"]) & (t < c["time_limit"])

    # Priority logic:
    # Repair takes precedence over inspection.
    action = np.where(ins_cond, 1, 0)
    action = np.where(rep_cond, 2, action)

    # Priority is the probability of failure.
    return action, pf
