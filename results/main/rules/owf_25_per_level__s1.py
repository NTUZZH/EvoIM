PARAMS = {
    # name: (value, low, high, scale)
    "tau_ins":   (0.000185, 1e-05, 0.1,  "log"),
    "tau_rep":   (0.0771,   0.01,  0.5,  "log"),
    "risk_mult": (0.123,    0.1,   5.0,  "linear"),
    "l0_weight": (17.2,     0.1,   50.0, "linear"),
    "l1_weight": (0.0444,   0.01,  1.0,  "linear"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    pf_next = assets["pf_next"]
    importance = assets["importance"]
    level = assets["level"]
    detected = (assets["last_outcome"] == 1).astype(np.float64)

    # Calculate risk growth weighted by importance
    risk_growth = (pf_next - pf) * c["risk_mult"] * importance

    # Actionable levels (0 and 1)
    can_act = (level < 2)

    # Action initialization
    actions = np.zeros_like(pf, dtype=int)

    # Repair logic: prioritize detected components, then high probability failures
    # Lowered tau_rep to trigger repairs sooner and mitigate risk cost
    repair_mask = (detected > 0) | (pf > c["tau_rep"])
    actions = np.where(repair_mask & can_act, 2, actions)

    # Inspection logic: only if not repairing, using a weighted score of pf and risk
    l_score = np.where(level == 0, pf * c["l0_weight"], pf * c["l1_weight"])

    # Score combines current probability, risk growth, and remaining time
    time_factor = (system["steps_left"] / system["horizon"])
    ins_score = (risk_growth + l_score) * time_factor

    # Apply inspection only if risk/probability exceeds threshold and no repair is planned
    inspect_mask = (ins_score > c["tau_ins"]) & (actions == 0) & can_act
    actions = np.where(inspect_mask, 1, actions)

    # Priority is weighted by the probability of failure in the next step
    priority = importance * pf_next

    return actions, priority
