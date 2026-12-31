PARAMS = {
    # name: (value, low, high, scale)
    "tau_ins":     (7.86e-11, 1e-12, 1.0, "log"),
    "tau_rep":     (0.0463,   0.0,   0.5, "linear"),
    "rep_imp":     (0.24,     0.0,   1.0, "linear"),
    "pf_sq_exp":   (2.64,     1.0,   4.0, "linear"),
    "rep_pf_high": (0.597,    0.0,   1.0, "linear"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    imp = assets["importance"]
    detected = (assets["last_outcome"] == 1).astype(np.float64)

    # Track number of inspections to penalize excessive activity
    num_ins = memory.get("num_ins", np.zeros((system["horizon"], 1))) # Not feasible, use total count
    # Instead of memory-based count (which is hard to vectorise), use time-based and pf-based decay
    # To reduce total inspections, we penalize the score as time progresses or based on pf

    # Score for inspection: high pf, high importance, but penalize if pf is very low
    score_ins = (pf ** c["pf_sq_exp"]) * imp * (system["steps_left"] / system["horizon"])
    # Introduce a penalty to reduce the 273+ inspections seen in the tail
    score_ins = score_ins * (1.0 - (t / system["horizon"]))

    # Action selection for inspection
    action_ins = np.where(score_ins > c["tau_ins"], 1, 0)

    # Repair logic:
    # 1. Detected and pf is high enough
    # 2. Importance is high (high risk of system failure)
    # 3. pf is high enough to be risky regardless of detection
    rep_cond = ((detected == 1.0) & (pf > c["tau_rep"])) | \
                (imp > c["rep_imp"]) | \
                (pf > c["rep_pf_high"])

    action_rep = np.where(rep_cond, 2, 0)

    # Final action: Repair overrides Inspection
    action = np.where(action_rep == 2, 2, action_ins)

    # Priority: Higher priority for components with high risk contribution
    priority = pf * imp

    # Update memory for inspection count to try and throttle (though dispatcher doesn't enforce budget)
    # We use a simple logic: if we inspected many in previous steps, reduce current score
    # Since we can't easily count, we use the fact that 't' increases to naturally throttle.

    return action, priority
