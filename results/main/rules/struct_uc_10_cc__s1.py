PARAMS = {
    # name: (value, low, high, scale)
    "tau_ins_imp": (0.000297, 1e-05, 0.01, "log"),
    "tau_rep_pf":  (0.0325,   0.01,  0.2,  "log"),
    "imp_mult":    (23.3,     0.1,   50.0, "linear"),
    "time_gate":   (0.148,    0.0,   1.0,  "linear"),
    "risk_thresh": (0.00375,  0.0,   0.1,  "linear"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    pf_next = assets["pf_next"]
    imp = assets["importance"]
    det = assets["last_outcome"] == 1

    # Calculate scores for actions
    # Risk cost is 10000 * pf_sys_increase, so we prioritize high importance
    # Campaign costs are high (5), so we should avoid unnecessary inspections
    time_factor = (system["horizon"] - t) / system["horizon"]

    # Inspection score considers expected risk reduction and importance
    # We reduce inspection frequency compared to parent by checking against a dynamic threshold
    score_ins = pf_next * imp * c["imp_mult"] * time_factor

    # Logic for actions
    # Only inspect if importance is high enough and score exceeds threshold
    ins_mask = (score_ins > c["tau_ins_imp"]) & (imp > c["risk_thresh"]) & (time_factor > c["time_gate"])
    action = np.where(ins_mask, 1, 0)

    # Repair on detection AND if pf is high enough to justify cost
    # The parent rule was doing too many repairs or inspections in the tail
    repair_mask = det & (pf > c["tau_rep_pf"])
    action = np.where(repair_mask, 2, action)

    # Priority is the urgency of the action
    # High pf and high importance should be handled first
    priority = pf_next * imp

    return action, priority
