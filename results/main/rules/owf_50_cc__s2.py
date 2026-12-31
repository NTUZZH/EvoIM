PARAMS = {
    # name: (value, low, high, scale)
    "max_ins":       (50,       1,   100,  "int"),
    "rep_priority":  (4.81,     0.1, 10.0, "linear"),
    "ins_weight":    (1.66,     0.5, 5.0,  "linear"),
    "rep_threshold": (0.000226, 0.0, 0.5,  "linear"),
    "rep_buffer":    (0.00185,  0.0, 0.5,  "linear"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    pf_next = assets["pf_next"]
    level = assets["level"]
    importance = assets["importance"]

    # Risk-weighted score for inspection
    risk_score = pf * importance * c["ins_weight"]

    # Decision to Inspect:
    # Level 1 is prioritized to reduce risk and manage campaign costs
    score_ins = risk_score + (1.0 - level) * 0.5
    is_ins = top(score_ins, c["max_ins"])

    # Decision to Repair:
    # Tightened threshold and buffer to avoid excessive repairs in high-noise/low-risk areas
    detected = (assets["last_outcome"] == 1)
    is_rep = detected & (pf > c["rep_threshold"]) & (pf_next > c["rep_buffer"])

    # Action priority:
    # Priority ensures repairs and high-risk inspections are handled first
    priority = pf * (1.0 + (1.0 - level) * c["rep_priority"])

    # Action selection: Repair > Inspect > No Action
    action = np.where(is_rep, 2, np.where(is_ins, 1, 0))

    return action, priority
