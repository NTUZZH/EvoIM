PARAMS = {
    # name: (value, low, high, scale)
    "tau_ins":     (2.91e-06, 1e-06,  0.1,   "log"),
    "tau_rep":     (0.000246, 0.0001, 0.5,   "log"),
    "risk_weight": (2.37,     1.0,    100.0, "log"),
    "l0_mult":     (92.8,     1.0,    100.0, "linear"),
    "l1_mult":     (0.000132, 1e-06,  0.01,  "linear"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    pf_next = assets["pf_next"]
    importance = assets["importance"]
    detected = (assets["last_outcome"] == 1)
    level = assets["level"]

    # Risk score based on the expected increase in failure probability
    # Multiplied by importance and a level-specific multiplier
    risk_score = (pf_next - pf) * importance * c["risk_weight"]

    level_mult = np.where(level == 0, c["l0_mult"], c["l1_mult"])
    score = risk_score * level_mult

    # Action logic:
    # 1. Repair if a detection is present and pf is significant
    # 2. Inspect if the risk score exceeds the threshold
    # 3. Level 2 is never acted upon
    action = np.where(score > c["tau_ins"], 1, 0)
    action = np.where(detected & (pf > c["tau_rep"]), 2, action)
    action = np.where(level == 2, 0, action)

    return action, pf
