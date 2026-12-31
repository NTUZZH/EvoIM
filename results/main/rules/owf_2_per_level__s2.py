PARAMS = {
    # name: (value, low, high, scale)
    "tau_ins_l0":  (0.000477, 1e-06, 0.1, "log"),
    "tau_ins_l1":  (0.0109,   1e-06, 0.1, "log"),
    "tau_rep_l0":  (1.19e-06, 1e-06, 0.5, "log"),
    "tau_rep_l1":  (2.78e-06, 1e-06, 0.5, "log"),
    "level_mult":  (0.65,     0.5,   2.0, "linear"),
    "risk_weight": (3.21,     0.5,   5.0, "linear"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    pf_next = assets["pf_next"]
    level = assets["level"]
    importance = assets["importance"]
    detected = assets["last_outcome"] == 1

    tau_ins = np.where(level == 0, c["tau_ins_l0"], c["tau_ins_l1"])
    tau_rep = np.where(level == 0, c["tau_rep_l0"], c["tau_rep_l1"])

    threshold_ins = tau_ins * (1.0 + level * (c["level_mult"] - 1.0))
    threshold_rep = tau_rep * (1.0 + level * (c["level_mult"] - 1.0))

    # Use pf_next and importance to identify high-risk components for proactive maintenance
    risk_score = (pf_next - pf) * importance * c["risk_weight"]
    action = np.where(risk_score > threshold_ins, 1, 0)
    action = np.where(detected & (pf > threshold_rep), 2, action)

    return action, pf
