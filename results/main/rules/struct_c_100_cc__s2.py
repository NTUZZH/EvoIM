PARAMS = {
    # name: (value, low, high, scale)
    "num1":         (30,       1,      30,   "int"),
    "num2":         (150,      1,      150,  "int"),
    "tau_ins":      (0.00248,  0.0001, 0.5,  "log"),
    "tau_rep_det":  (0.256,    0.01,   0.9,  "log"),
    "tau_rep_risk": (0.196,    0.01,   0.9,  "log"),
    "tau_camp_lim": (0.000228, 0.0001, 0.5,  "log"),
    "base_rep_cap": (5,        1,      30,   "int"),
    "risk_sens":    (1.14,     0.5,    5.0,  "linear"),
    "score_mult":   (11.3,     1.0,    20.0, "linear"),
    "imp_weight":   (0.964,    0.1,    5.0,  "linear"),
    "t_limit":      (26,       0,      30,   "int"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    pf_next = assets["pf_next"]
    importance = assets["importance"]
    detected = (assets["last_outcome"] == 1)
    pf_sys = system["pf_sys"]
    steps_left = system["steps_left"]

    # Inspection: Target components with significant importance and pf, restricted by time
    ins_mask = (pf > c["tau_ins"]) & (importance > c["tau_camp_lim"]) & (t < c["t_limit"])

    # Repair Logic:
    # 1. Detected components are high priority.
    # 2. Proactive repair for high pf_next and high importance.
    # 3. Increase repair volume as time progresses or risk increases.
    rep_det = detected & (pf > c["tau_rep_det"])
    rep_risk = (pf_next > c["tau_rep_risk"]) & (importance > c["tau_ins"])

    # Scoring: Weight importance and pf_next heavily.
    repair_score = (pf_next * importance * c["score_mult"]) + (importance * c["imp_weight"])

    # Dynamic repair capacity: increase capacity if system risk is high or time is late.
    # This addresses the low repair count in previous versions.
    dynamic_cap = c["base_rep_cap"] + (pf_sys * c["risk_sens"] * c["num1"]).astype(int)
    dynamic_cap = np.clip(dynamic_cap, 1, c["num2"])

    # Selection: prioritize high scores within the dynamic budget.
    repair_mask = (rep_det | rep_risk) & top(repair_score, dynamic_cap)

    # Action assignment
    action = np.zeros(pf.shape)
    action[ins_mask] = 1
    action[repair_mask] = 2

    return action, repair_score
