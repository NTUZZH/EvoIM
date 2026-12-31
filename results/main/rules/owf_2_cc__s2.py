PARAMS = {
    # name: (value, low, high, scale)
    "tau_ins":       (0.173,    0.01,   0.2, "log"),
    "tau_rep":       (0.000474, 0.0001, 0.1, "log"),
    "time_weight":   (0.471,    0.1,    0.9, "linear"),
    "level_0_bonus": (0.242,    0.0,    0.5, "linear"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    importance = assets["importance"]
    level = assets["level"]

    # Risk score remains the priority to focus on high-risk components
    risk_score = pf * importance

    # Inspection Logic: Proactive based on risk and time
    # Using a threshold on pf scaled by importance to trigger inspections early
    ins_score = (pf * importance > c["tau_ins"]).astype(float)
    ins_score = ins_score + (level == 0) * c["level_0_bonus"]
    ins_score = ins_score * (1.0 + t * c["time_weight"])

    # Repair Logic: Reactive to detection with a safety check on pf
    detected = (assets["last_outcome"] == 1)
    repairable = (level < 2)
    urgent_repair = (pf > c["tau_rep"])
    repair_req = detected & repairable & urgent_repair

    # Action selection
    action = np.where(ins_score > 0.5, 1, 0)
    action = np.where(repair_req, 2, action)

    # Ensure level 2 is never acted upon
    action = np.where(level == 2, 0, action)

    return action, risk_score
