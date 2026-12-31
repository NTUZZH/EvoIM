PARAMS = {
    # name: (value, low, high, scale)
    "num1":               (0.0571,  0.01,  1.0, "log"),
    "tau_ins":            (0.00097, 1e-06, 0.5, "log"),
    "tau_rep":            (0.0117,  1e-06, 0.5, "log"),
    "importance_weight":  (0.0857,  0.0,   1.0, "linear"),
    "time_cutoff_factor": (0.879,   0.1,   1.0, "linear"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    importance = assets["importance"]
    detected = assets["last_outcome"] == 1

    # Adjust thresholds: higher tau_ins reduces total inspections.
    # time_cutoff_factor prevents excessive inspections in the final steps.
    adj_ins_thresh = c["tau_ins"] * (1.0 + (t / system["horizon"])) * (1.0 - importance * c["importance_weight"])
    adj_rep_thresh = c["tau_rep"] * (1.0 + (t / system["horizon"])) * (1.0 - importance * c["importance_weight"])

    time_limit = system["horizon"] * c["time_cutoff_factor"]

    # Action logic:
    # 1. Repair if detected and pf is above a threshold (high confidence of failure)
    # 2. Inspect if pf is above a lower threshold, within time limit, and not already being repaired
    # 3. Otherwise, NO_ACTION

    action = np.zeros(pf.shape, dtype=int)

    # Repair logic
    repair_mask = (detected & (pf > adj_rep_thresh)) | (pf > c["num1"])
    action[repair_mask] = 2

    # Inspection logic (only if not repairing and within time limit)
    inspect_mask = (pf > adj_ins_thresh) & (~repair_mask) & (t < time_limit)
    action[inspect_mask] = 1

    # Priority is pf scaled by importance and time remaining
    priority = pf * importance * (system["steps_left"] / system["horizon"])

    return action, priority
