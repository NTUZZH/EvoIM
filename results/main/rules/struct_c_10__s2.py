PARAMS = {
    # name: (value, low, high, scale)
    "tau_ins":           (0.00101, 0.001, 0.1, "log"),
    "tau_rep_risk":      (0.0252,  1e-06, 0.5, "log"),
    "tau_rep_det":       (0.0224,  1e-06, 0.5, "log"),
    "importance_weight": (3.03,    0.1,   5.0, "linear"),
    "time_decay":        (0.906,   0.0,   2.0, "linear"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    importance = assets["importance"]
    detected = (assets["last_outcome"] == 1).astype(np.float64)

    # Calculate dynamic inspection threshold
    # Higher importance and later time reduce the threshold (making it more likely to inspect)
    # But we want to be more selective early to save costs.
    time_factor = 1.0 + (t / system["horizon"]) * c["time_decay"]
    effective_tau_ins = c["tau_ins"] * time_factor / (1.0 + importance * c["importance_weight"])

    # Action 1: Inspection
    # We inspect if the probability of failure is high enough relative to its importance
    action = np.where(pf > effective_tau_ins, 1, 0)

    # Action 2: Repair
    # Case A: Repair if detected and pf is significant
    # Case B: Proactive repair if pf is very high and importance is high (system risk)
    repair_req = (detected == 1) & (pf > c["tau_rep_det"])
    proactive_repair = (pf > c["tau_rep_risk"]) & (importance > 0.5)

    # Combine repair conditions
    repair_action = np.where(repair_req | proactive_repair, 2, action)

    return repair_action, pf
