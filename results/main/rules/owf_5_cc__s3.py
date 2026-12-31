PARAMS = {
    # name: (value, low, high, scale)
    "num1":        (1.82,     1.0,   100.0, "log"),
    "num2":        (19.4,     0.3,   30.0,  "log"),
    "tau_ins":     (0.0976,   1e-06, 0.5,   "log"),
    "tau_rep":     (0.000505, 1e-06, 0.5,   "log"),
    "time_factor": (0.0793,   0.0,   0.2,   "linear"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    pf_next = assets["pf_next"]
    importance = assets["importance"]
    level = assets["level"]
    last_outcome = assets["last_outcome"]

    # Calculate risk and age to modulate inspection frequency
    risk_growth = np.maximum(0, pf_next - pf) * importance
    # Higher risk and later time steps increase inspection priority
    inspection_score = pf + (risk_growth * c["num1"]) + (t * c["time_factor"])

    # Action initialization
    action = np.zeros(pf.shape, dtype=int)

    # Level 0 and 1 only
    is_actable = (level < 2)

    # Inspection logic: threshold is higher for level 1 due to campaign costs
    # and higher repair costs.
    ins_thresh = np.where(level == 1, c["tau_ins"] * c["num2"], c["tau_ins"])
    action = np.where(is_actable & (inspection_score > ins_thresh), 1, action)

    # Repair logic: Only repair if detected AND risk is high enough to justify
    # the repair cost and the potential campaign cost.
    detected = (last_outcome == 1)
    # Repair is more conservative to avoid the 'tail' of too many repairs
    repair_thresh = np.where(level == 1, c["tau_rep"] * 2.0, c["tau_rep"])
    action = np.where(detected & (pf > repair_thresh), 2, action)

    # Final safety check
    action = np.where(level == 2, 0, action)

    return action, pf
