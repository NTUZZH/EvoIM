PARAMS = {
    # name: (value, low, high, scale)
    "rep_thresh":  (0.041,   0.005, 0.2, "log"),
    "ins_thresh":  (0.00111, 0.001, 0.1, "log"),
    "risk_weight": (0.17,    0.1,   2.0, "log"),
    "early_time":  (26,      0,     30,  "int"),
    "ins_freq":    (1,       1,     10,  "int"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    importance = assets["importance"]

    # Determine repair eligibility (high probability of failure)
    rep_mask = (pf > c["rep_thresh"])

    # Determine inspection eligibility (moderate probability, not yet repaired, periodic)
    ins_mask = (pf > c["ins_thresh"]) & (~rep_mask) & (t < c["early_time"]) & (t % c["ins_freq"] == 0)

    # Score based on risk contribution and importance
    # We want to prioritize repairs and inspections on components with high risk impact
    score = pf * importance * c["risk_weight"]

    # Select components to act upon.
    # Since there is no budget, we can act on all that meet criteria,
    # but we keep a soft limit via importance to prioritize the most critical ones.
    # However, the feedback suggests we are over-inspecting.
    # Let's use a strict mask to ensure we don't over-inspect.

    action = np.zeros_like(pf)
    action[rep_mask] = 2
    action[ins_mask] = 1

    # Priority is pf to ensure the most failed-prone components are handled first by the dispatcher
    return action, pf
