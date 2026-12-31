PARAMS = {
    # name: (value, low, high, scale)
    "tau_ins":   (0.000208, 1e-06, 1.0,   "log"),
    "tau_rep":   (0.0878,   0.01,  0.9,   "log"),
    "risk_thr":  (0.263,    0.01,  0.9,   "log"),
    "imp_mult":  (6.13,     0.1,   100.0, "log"),
    "min_steps": (5,        1,     15,    "int"),
    "ins_limit": (2,        1,     3,     "int"),
    "rep_limit": (2,        1,     3,     "int"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    importance = assets["importance"]
    detected = assets["last_outcome"] == 1
    steps_left = system["steps_left"]

    # Risk-based scoring
    risk_score = pf * importance * c["imp_mult"]

    # Inspection Logic:
    # We want to inspect when risk is significant but not so high that repair is mandatory.
    # We reduce inspections in the final steps to avoid useless costs.
    ins_trigger = (risk_score > c["tau_ins"]) & \
                  (steps_left > c["min_steps"]) & \
                  (pf < c["risk_thr"])

    ins_mask = top(risk_score, c["ins_limit"])
    action = np.where(ins_trigger & ins_mask, 1, 0)

    # Repair Logic:
    # Repair if detected and some probability exists, or if failure probability is critical.
    # We use importance to select the most critical component to repair.
    repair_need = (detected & (pf > c["tau_rep"])) | (pf > c["risk_thr"])

    rep_score = pf * importance
    rep_mask = top(rep_score, c["rep_limit"])

    repair_action = np.where(repair_need & rep_mask, 2, 0)

    # Final action selection: Repair overrides inspection.
    final_action = np.where(repair_action == 2, 2, action)

    return final_action, pf
