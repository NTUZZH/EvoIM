PARAMS = {
    # name: (value, low, high, scale)
    "tau_ins":   (1e-06,    1e-06, 0.1,    "log"),
    "tau_rep":   (0.000588, 1e-06, 0.1,    "log"),
    "min_gap":   (1.0,      1.0,   5.0,    "linear"),
    "risk_mult": (745.0,    500.0, 1000.0, "linear"),
    "lv1_gate":  (0.18,     0.1,   0.6,    "linear"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    importance = assets["importance"]
    is_actable = assets["level"] < 2
    detected = assets["last_outcome"] == 1

    # Risk score considers the impact of the component on the turbine
    risk_score = pf * importance * c["risk_mult"]

    # Repair if detected and pf is high enough
    repair_req = detected & (pf > c["tau_rep"]) & is_actable

    # Inspection logic: gate level 1 to avoid high risk costs
    can_insp = (risk_score > c["tau_ins"]) & is_actable & (~repair_req)
    can_insp = np.where(assets["level"] == 1, can_insp & (pf > c["lv1_gate"]), can_insp)

    # Cooldown check to prevent redundant actions
    can_insp = can_insp & ((assets["steps_since_inspection"] > c["min_gap"]) |
                            (assets["steps_since_repair"] > c["min_gap"]))

    action = np.where(repair_req, 2, 0)
    action = np.where((action == 0) & can_insp, 1, action)
    action = np.where(assets["level"] == 2, 0, action)

    priority = np.where(action == 2, pf * importance,
                        np.where(action == 1, risk_score, pf))

    return action, priority
