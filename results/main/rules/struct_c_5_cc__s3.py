PARAMS = {
    # name: (value, low, high, scale)
    "tau_ins":   (0.007, 1e-06, 0.5, "log"),
    "tau_rep":   (0.025, 0.01,  0.5, "log"),
    "risk_mult": (0.5,   0.0,   1.0, "linear"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    importance = assets["importance"]
    pf_sys = system["pf_sys"]
    detected = (assets["last_outcome"] == 1).astype(np.int32)

    # Inspection score: prioritize high importance and pf
    score_ins = (pf + importance) * (1.0 - t / system["horizon"])
    action = np.where(score_ins > c["tau_ins"], 1, 0)

    # Repair logic: repair if detected and pf is significant.
    # We use importance * pf_sys to prioritize the most critical components.
    # This naturally limits simultaneous repairs via the dispatcher/priority if needed,
    # but here we just check the condition.
    rep_cond = (detected == 1) & (pf > c["tau_rep"])
    action = np.where(rep_cond, 2, action)

    # Priority: Repairs are highest, followed by high risk components.
    priority = np.where(action == 2, 1.0, pf * importance * (1.0 + c["risk_mult"]))

    return action, priority
