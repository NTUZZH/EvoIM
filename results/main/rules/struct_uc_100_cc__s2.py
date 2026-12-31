PARAMS = {
    # name: (value, low, high, scale)
    "tau_ins":   (0.00662,  0.0005, 0.1,    "log"),
    "tau_rep":   (0.255,    0.01,   0.8,    "log"),
    "risk_mult": (33.1,     10.0,   1000.0, "log"),
    "imp_min":   (8.72e-05, 1e-05,  0.01,   "log"),
    "late_t":    (4,        0,      30,     "int"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    pf_next = assets["pf_next"]
    imp = assets["importance"]
    detected = assets["last_outcome"] == 1
    steps_left = system["steps_left"]

    # Risk-based metric to identify components that contribute most to system failure probability
    # The risk cost is 10000 * increase in pf_sys.
    # importance is d(pf_sys)/d(pf), so risk is proportional to importance * pf_next.
    risk_score = pf_next * imp * c["risk_mult"]

    # Action logic
    # 1. Repair if detected (guaranteed high damage)
    # 2. Repair if pf exceeds a threshold or if risk score is high enough
    # 3. Inspect only if pf is above a threshold, importance is high, and we have time left.

    # We use a stricter repair condition to minimize the number of repairs (which are expensive)
    # but prioritize those with high risk_score to avoid the 10000x penalty.
    rep_cond = (detected & (pf > c["tau_rep"])) | \
                (pf > c["tau_rep"]) | \
                (risk_score > 2.0)

    # Inspection is expensive due to campaign costs; use a conservative threshold.
    ins_cond = (pf_next > c["tau_ins"]) & \
                (imp > c["imp_min"]) & \
                (steps_left > c["late_t"])

    action = np.where(rep_cond, 2, np.where(ins_cond, 1, 0))

    return action, pf
