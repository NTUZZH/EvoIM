PARAMS = {
    # name: (value, low, high, scale)
    "tau_ins":     (1.02e-09, 1e-09, 0.1,   "log"),
    "tau_rep":     (0.0704,   0.0,   0.5,   "linear"),
    "max_t_rep":   (20,       0,     20,    "int"),
    "level_0_w":   (35.0,     1.0,   50.0,  "linear"),
    "level_1_w":   (0.668,    0.0,   1.0,   "linear"),
    "rep_cool":    (1,        1,     10,    "int"),
    "min_pf_rep":  (0.00306,  0.0,   0.5,   "linear"),
    "rep_penalty": (9.89,     0.0,   100.0, "linear"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    pf_next = assets["pf_next"]
    importance = assets["importance"]
    level = assets["level"]

    weights = np.where(level == 0, c["level_0_w"], c["level_1_w"])
    risk_score = pf_next * importance * weights

    # Track history to prevent redundant actions
    last_rep_t = memory.get("last_repair_t", -c["rep_cool"])

    detected = (assets["last_outcome"] == 1)
    # Only repair if cooled down and pf is significant
    is_cooled = (t - last_rep_t) > c["rep_cool"]

    # Repair Condition
    rep_cond = (detected & is_cooled & (pf > c["min_pf_rep"])) | \
                ((risk_score > c["tau_rep"]) & (t < c["max_t_rep"]))

    # Ensure we don't repair level 2 (though assets.level restricts it anyway)
    rep_cond = np.where(level == 2, False, rep_cond)

    # Inspection Condition: Only if not repairing and risk is high
    # Level 1 needs a significantly higher threshold due to higher inspection cost
    ins_base = (risk_score > c["tau_ins"]) & (~rep_cond)
    ins_cond = np.where(level == 1, ins_base & (risk_score > c["tau_rep"]), ins_base)

    action = np.where(rep_cond, 2, np.where(ins_cond, 1, 0))

    # Priority: High for repairs, then by risk_score
    priority = np.where(action == 2, c["rep_penalty"], risk_score)

    # Update memory for repair cooldown
    memory["last_repair_t"] = np.where(action == 2, t, last_rep_t)

    return action, priority
