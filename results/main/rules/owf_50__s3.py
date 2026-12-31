PARAMS = {
    # name: (value, low, high, scale)
    "tau_ins_l0": (1e-07,   1e-07, 0.1,  "log"),
    "tau_ins_l1": (0.504,   0.1,   10.0, "log"),
    "tau_rep_l0": (0.00557, 0.001, 0.5,  "log"),
    "tau_rep_l1": (0.571,   0.1,   5.0,  "log"),
    "risk_mult":  (3.08,    0.5,   10.0, "linear"),
    "time_decay": (0.5,     0.5,   1.0,  "linear"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    pf_next = assets["pf_next"]
    importance = assets["importance"]
    level = assets["level"]
    last_outcome = assets["last_outcome"]

    # Risk score based on importance and expected failure
    risk_score = pf_next * importance * c["risk_mult"]

    # Thresholds for action
    ins_thresh = np.where(level == 0, c["tau_ins_l0"], c["tau_ins_l1"])
    rep_thresh = np.where(level == 0, c["tau_rep_l0"], c["tau_rep_l1"])

    # Logic for repair: must be detected and risk must be high
    detected = (last_outcome == 1)
    repair_cond = detected & (risk_score > rep_thresh)

    # Logic for inspection: risk must be high, not repairing, and adjusted by time decay
    # Higher t reduces the inspection urgency slightly to save costs
    inspect_cond = (risk_score > ins_thresh) & (~repair_cond) & (risk_score > (1.0 - (t * (1.0 - c["time_decay"]))))

    # Action selection
    action = np.zeros_like(pf)
    action = np.where(repair_cond, 2, action)
    action = np.where(inspect_cond, 1, action)

    # Priority is the risk score
    return action, risk_score
