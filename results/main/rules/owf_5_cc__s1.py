PARAMS = {
    # name: (value, low, high, scale)
    "tau_ins_l0":   (0.00102, 0.001, 0.2, "log"),
    "tau_ins_l1":   (0.133,   0.001, 0.2, "log"),
    "tau_rep_base": (0.00151, 0.001, 0.5, "linear"),
    "rep_imp_mult": (3.14,    0.5,   5.0, "linear"),
    "risk_mult":    (0.699,   0.1,   1.0, "linear"),
    "time_weight":  (0.0155,  0.0,   0.1, "linear"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    imp = assets["importance"]
    level = assets["level"]
    is_actable = (level < 2)
    detected = (assets["last_outcome"] == 1)

    # Thresholds for inspection are increased to avoid frequent campaign costs
    base_ins = np.where(level == 0, c["tau_ins_l0"], c["tau_ins_l1"])
    time_adj = (t / system["horizon"]) * c["time_weight"]
    ins_thresh = base_ins - time_adj

    # Risk scoring
    risk_score = pf * imp * c["risk_mult"]

    # Inspection logic: stricter threshold to minimize campaign costs
    do_inspect = (risk_score > ins_thresh) & is_actable

    # Repair logic: trigger repair if detected and pf is significant
    high_risk_repair = (pf > c["tau_rep_base"] * (1.0 / (imp * c["rep_imp_mult"])))
    do_repair = (detected & high_risk_repair) & is_actable

    # Action selection: Repair (2) > Inspect (1) > None (0)
    action = np.where(do_repair, 2, np.where(do_inspect, 1, 0))

    # Priority: Repairs first, then inspections
    priority = np.where(action == 2, 1.0, np.where(action == 1, 0.5, 0.0))

    return action.astype(np.int32), priority
