PARAMS = {
    # name: (value, low, high, scale)
    "tau_ins":   (1.31e-07, 1e-07, 0.1,   "log"),
    "tau_rep":   (0.00208,  1e-06, 0.5,   "log"),
    "risk_mult": (42.5,     0.1,   100.0, "linear"),
    "rep_limit": (0,        0,     2,     "int"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    pf_next = assets["pf_next"]
    importance = assets["importance"]
    level = assets["level"]

    # Simplified risk score: growth impact weighted by structural importance
    risk_score = (pf_next - pf) * importance * c["risk_mult"] + pf * importance

    # Action 1: Inspection based on risk score
    action = np.where(risk_score > c["tau_ins"], 1, 0)

    # Action 2: Repair if detected and pf_next is high enough
    # This addresses the "over-represented repairs" by requiring a higher pf_next threshold
    detected = (assets["last_outcome"] == 1)
    repair_trigger = detected & (pf_next > c["tau_rep"])
    action = np.where(repair_trigger, 2, action)

    # Enforce structural constraints: level 2 cannot be acted on
    action = np.where(level > c["rep_limit"], 0, action)

    return action, pf
