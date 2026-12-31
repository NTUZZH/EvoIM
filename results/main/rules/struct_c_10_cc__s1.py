PARAMS = {
    # name: (value, low, high, scale)
    "tau_ins":   (0.0129, 0.0001, 0.1, "log"),
    "tau_rep":   (0.0434, 0.001,  0.5, "log"),
    "risk_mult": (1.03,   0.1,    5.0, "linear"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    importance = assets["importance"]
    detected = (assets["last_outcome"] == 1)
    steps_left = system["steps_left"]
    horizon = system["horizon"]

    # Dynamic thresholds for inspection and repair
    adj_tau_ins = c["tau_ins"] * (1.0 + (t / horizon))
    adj_tau_rep = c["tau_rep"] * (1.0 - (steps_left / horizon))

    # Inspection logic
    ins_score = pf + (importance * c["risk_mult"])
    action = np.where(ins_score > adj_tau_ins, 1, 0)

    # Repair logic: Only repair if detected AND pf is high enough.
    # We remove the top() selection to simplify and reduce concurrent repair costs.
    # This helps avoid the "multiple repairs in one step" penalty seen in the tail.
    repair_cond = detected & (pf > adj_tau_rep)

    # Final action: Repair overrides inspection
    action = np.where(repair_cond, 2, action)

    return action, pf
