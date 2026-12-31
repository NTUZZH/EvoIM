PARAMS = {
    # name: (value, low, high, scale)
    "num1":       (197.0,    2.0,   200.0, "log"),
    "tau_ins":    (1.13e-06, 1e-06, 0.1,   "log"),
    "tau_rep":    (0.00106,  0.001, 0.5,   "log"),
    "imp_weight": (15.8,     1.0,   50.0,  "linear"),
    "cost_ratio": (1.99,     0.1,   2.0,   "linear"),
    "risk_limit": (0.00262,  0.001, 0.1,   "log"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    pf_next = assets["pf_next"]
    imp = assets["importance"]
    detected = assets["last_outcome"] == 1
    lvl = assets["level"]

    # Adjust importance by cost-effectiveness
    eff_imp = imp * (1.0 - (lvl * c["cost_ratio"]))

    # Risk score based on expected future failure probability increase
    risk_growth = (pf_next - pf) * eff_imp
    history_factor = (1.0 / (1.0 + assets["steps_since_inspection"])) * (1.0 / (1.0 + assets["steps_since_repair"]))
    risk_score = risk_growth * c["imp_weight"] * history_factor

    # Time urgency
    steps_left = system["steps_left"]
    time_urgency = np.where(steps_left > 0, 1.0 - (steps_left / c["num1"]), 0.0)

    # Inspection trigger: combine risk growth and time urgency
    ins_trigger = risk_score > (c["tau_ins"] * (1.0 - time_urgency))
    action = np.where(ins_trigger, 1, 0)

    # Repair trigger: use both detection and high risk/pf
    rep_trigger = detected & ((pf > c["tau_rep"]) | (risk_score > c["risk_limit"]))
    action = np.where(rep_trigger, 2, action)

    # Priority: high risk growth and pending repairs get highest priority
    priority = pf + (action == 2) * 1.0 + (action == 1) * 0.5

    return action, priority
