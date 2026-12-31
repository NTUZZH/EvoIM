PARAMS = {
    # name: (value, low, high, scale)
    "pf_threshold":  (0.075,   0.01,   0.2,     "log"),
    "rep_threshold": (0.045,   0.01,   0.3,     "linear"),
    "risk_coeff":    (39400.0, 5000.0, 50000.0, "linear"),
    "time_limit":    (0.848,   0.1,    1.0,     "linear"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    pf_next = assets["pf_next"]
    imp = assets["importance"]
    last_out = assets["last_outcome"]

    # Risk calculation
    risk_val = imp * (pf_next - pf) * c["risk_coeff"]

    # Repair logic: Detection and high pf
    is_detected = (last_out == 1)
    is_crit = (pf > c["rep_threshold"])
    repair_mask = is_detected & is_crit

    # Inspection logic: Combined risk/latent trigger with time limit
    # Simplified: trigger if risk is high OR pf exceeds threshold, within time
    trigger = (risk_val > 1.0) | (pf > c["pf_threshold"])
    time_allowed = (t < (system["horizon"] * c["time_limit"]))
    needs_ins = trigger & time_allowed

    # Action selection
    action = np.where(repair_mask, 2, 0)
    action = np.where(needs_ins & (action == 0), 1, action)

    # Priority: Importance weighted by potential failure
    priority = imp * pf_next

    return action, priority
