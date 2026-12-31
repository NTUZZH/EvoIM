PARAMS = {
    # name: (value, low, high, scale)
    "tau_ins":       (0.0005,  1e-06, 0.1,  "log"),
    "tau_rep":       (0.0793,  1e-06, 0.5,  "log"),
    "risk_mult":     (9.86,    0.1,   10.0, "linear"),
    "imp_threshold": (0.00179, 0.0,   1.0,  "linear"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    importance = assets["importance"]
    detected = assets["last_outcome"] == 1

    # Reduced tau_ins and added importance gate to lower inspection costs
    action = np.where((pf > c["tau_ins"]) & (importance > c["imp_threshold"]), 1, 0)

    # Repair: Triggered by detection, very high pf, or high-importance components
    repair_threshold = c["tau_rep"] / (1.0 + importance * c["risk_mult"])

    # Priority 2 (REPAIR) overrides 1 (INSPECT) and 0 (NO_ACTION)
    action = np.where(detected & (pf > c["tau_rep"]), 2, action)
    action = np.where(pf > repair_threshold, 2, action)

    return action, pf
