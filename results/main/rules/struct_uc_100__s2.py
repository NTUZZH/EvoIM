PARAMS = {
    # name: (value, low, high, scale)
    "tau_ins":     (0.00481, 0.0005, 0.05, "log"),
    "tau_rep_det": (0.139,   0.01,   0.9,  "log"),
    "risk_rep":    (0.0112,  0.001,  0.5,  "log"),
    "time_limit":  (25.2,    0.0,    30.0, "linear"),
    "top_n":       (14,      1,      100,  "int"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    imp = assets["importance"]
    detected = assets["last_outcome"] == 1

    # Risk score represents the expected impact on system failure
    risk_score = pf * imp

    # Decision to repair:
    # If detected, repair if pf is high enough.
    # If not detected, repair only if the component is critical (high risk_score).
    is_repair = np.where(detected & (pf > c["tau_rep_det"]), 2, 0)
    is_repair = np.where(risk_score > c["risk_rep"], 2, is_repair)

    # Decision to inspect:
    # Inspect if pf or risk is above a threshold, weighted by importance.
    # We limit the number of inspections to stay within budget and reduce noise.
    ins_score = pf + risk_score
    is_active = t < c["time_limit"]
    is_inspect = np.where((ins_score > c["tau_ins"]) & is_active, 1, 0)

    # Use top_n to focus on components with the highest risk/uncertainty
    is_inspect = is_inspect & top(ins_score, c["top_n"])

    # Action selection: Repair overrides Inspection
    action = np.where(is_repair == 2, 2, is_inspect)

    # Priority is set by risk score to prioritize critical failures
    priority = risk_score

    return action, priority
