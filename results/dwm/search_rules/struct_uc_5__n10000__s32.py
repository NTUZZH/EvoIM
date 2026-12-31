# struct_uc_5, searched in the model estimated from 10000 records (data set 1), search seed 32, 200 calls
PARAMS = {
    # name: (value, low, high, scale)
    "repair_threshold":  (0.0846,  0.01,  0.2,  "log"),
    "inspect_threshold": (0.00267, 0.001, 0.2,  "log"),
    "risk_weight":       (0.935,   0.5,   10.0, "log"),
    "time_decay":        (0.129,   0.05,  0.9,  "log"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    pf_next = assets["pf_next"]
    importance = assets["importance"]
    steps_left = system["steps_left"]
    horizon = system["horizon"]

    # Risk score combines failure probability, system importance, and time remaining
    risk_score = pf_next * importance * c["risk_weight"]

    # Repair if pf is high or risk is very high
    repair_mask = (pf_next > c["repair_threshold"]) | (risk_score > c["repair_threshold"])

    # Inspection is used to gather info when pf is uncertain but not yet critical for repair
    # Increased inspect_threshold and time_decay to lower total inspection counts.
    time_factor = steps_left / horizon
    inspect_mask = (pf > c["inspect_threshold"]) & (~repair_mask) & (time_factor > c["time_decay"])

    # Determine actions
    action = np.zeros(pf.shape, dtype=int)
    action[repair_mask] = 2
    action[inspect_mask] = 1

    # Priority is the probability of failure to ensure critical components are handled first
    priority = pf_next

    return action, priority
