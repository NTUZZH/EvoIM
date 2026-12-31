PARAMS = {
    # name: (value, low, high, scale)
    "tau_ins":     (1.39e-05, 1e-06, 1.0, "log"),
    "tau_rep":     (0.0363,   1e-06, 0.5, "log"),
    "imp_scale":   (1.36,     0.0,   2.0, "linear"),
    "common_mult": (1.58,     0.0,   2.0, "linear"),
    "decay":       (0.0363,   0.0,   0.2, "linear"),
    "min_pf":      (0.002,    0.0,   1.0, "linear"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    importance = assets["importance"]
    detected = assets["last_outcome"] == 1
    common = system["common_factor"]

    # Risk score calculation with aggressive time decay and common factor adjustment
    risk_score = pf * importance * c["imp_scale"]
    risk_score = risk_score * (1.0 + common * c["common_mult"])
    risk_score = risk_score * (1.0 - (t * c["decay"]))

    # Actions: Inspection requires both a risk score threshold and a minimum pf to reduce cost
    action = np.where((risk_score > c["tau_ins"]) & (pf > c["min_pf"]), 1, 0)

    # Repair logic: Repair if detected and pf is above threshold
    action = np.where(detected & (pf > c["tau_rep"]), 2, action)

    # Priority: Priority is pf as requested
    return action, pf
