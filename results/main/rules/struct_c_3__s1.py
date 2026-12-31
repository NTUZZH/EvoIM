PARAMS = {
    # name: (value, low, high, scale)
    "pf_repair_thresh":  (0.045,   0.01,  0.9,   "linear"),
    "pf_inspect_thresh": (0.00608, 0.001, 0.5,   "linear"),
    "risk_mult":         (120.0,   1.0,   500.0, "linear"),
    "num1":              (0.45,    0.001, 1.0,   "linear"),
    "num2":              (0.05,    0.0,   0.5,   "linear"),
    "steps_left_limit":  (7,       1,     30,    "int"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    imp = assets["importance"]
    pf_sys = system["pf_sys"]
    steps_left = system["steps_left"]

    # Risk score now more heavily weighted on system failure probability and importance
    risk_score = imp * pf * c["risk_mult"]
    # Repair if individual risk is high or system is already nearing failure
    rep_cond = (pf > c["pf_repair_thresh"]) | (risk_score > c["num1"]) | (pf_sys > c["num2"])

    # Inspect if damage is noticeable but not yet critical, and time allows
    ins_cond = (pf > c["pf_inspect_thresh"]) & (steps_left > c["steps_left_limit"])

    # Create action array: Priority 2 for Repair, 1 for Inspect, 0 for No Action
    action = np.full(pf.shape, 0)
    action = np.where(rep_cond, 2, action)
    action = np.where(ins_cond & (action == 0), 1, action)

    # Priority based on risk to ensure critical components are handled first
    priority = pf * imp

    return action, priority
