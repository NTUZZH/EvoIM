PARAMS = {
    # name: (value, low, high, scale)
    "tau_ins":    (0.0227,   0.001, 0.5, "log"),
    "tau_rep":    (0.0687,   0.01,  0.5, "linear"),
    "risk_gate":  (0.000279, 0.0,   0.5, "linear"),
    "late_limit": (6,        1,     10,  "int"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    imp = assets["importance"]
    pf_sys = system["pf_sys"]
    common = system["common_factor"]

    # Inspection logic: triggered by individual probability and common factor influence
    ins_score = pf + (common * imp)
    ins_cond = (ins_score > c["tau_ins"]) & (t < (system["horizon"] - c["late_limit"]))

    # Repair logic: repair if detected and pf is above threshold or system risk is significant
    # This targets the high risk costs observed in the feedback report.
    detected = (assets["last_outcome"] == 1)
    rep_cond = detected & ((pf > c["tau_rep"]) | (pf_sys > c["risk_gate"]))

    # Action Selection
    action = np.zeros(pf.shape, dtype=int)
    # Priority of repair over inspection is handled by sequence of np.where
    action = np.where(ins_cond, 1, action)
    action = np.where(rep_cond, 2, action)

    # Priority is pf for the dispatcher
    priority = pf

    return action, priority
