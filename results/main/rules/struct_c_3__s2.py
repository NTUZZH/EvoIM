PARAMS = {
    # name: (value, low, high, scale)
    "tau_ins":   (0.000107, 1e-06, 0.5, "log"),
    "tau_rep":   (0.0774,   1e-06, 0.5, "log"),
    "min_p_det": (0.146,    0.0,   0.9, "linear"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    p_det = assets["p_detect"]
    last_out = assets["last_outcome"]
    imp = assets["importance"]

    # Repair logic: If detected and pf is high enough
    is_repair = (last_out == 1) & (pf > c["tau_rep"])

    # Inspection logic: If score exceeds threshold and detection probability is useful
    is_inspect = (pf * imp > c["tau_ins"]) & (p_det > c["min_p_det"])

    # Action selection: Repair takes precedence over inspection
    action = np.where(is_repair, 2, np.where(is_inspect, 1, 0))

    # Priority is based on the risk (pf * importance)
    priority = pf * imp
    return action, priority
