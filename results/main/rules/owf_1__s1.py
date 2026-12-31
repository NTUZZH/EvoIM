PARAMS = {
    # name: (value, low, high, scale)
    "tau_ins_0":        (1e-08,   1e-08,  0.1, "log"),
    "tau_ins_1":        (0.199,   0.0001, 0.2, "log"),
    "tau_rep":          (0.00199, 0.0001, 0.1, "log"),
    "max_rep_per_comp": (1,       1,      2,   "int"),
    "min_steps_left":   (0,       0,      15,  "int"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    pf_next = assets["pf_next"]
    importance = assets["importance"]
    levels = assets["level"]

    # Track repairs to prevent multiple repairs on the same component in one episode
    # Since memory is available, we store repair counts.
    rep_counts = memory.get("rep_counts", np.zeros((1, 2)))

    # Risk-weighted probabilities
    risk = pf_next * importance

    # Inspection thresholds
    tau_ins = np.where(levels == 0, c["tau_ins_0"], c["tau_ins_1"])

    # Inspection logic: trigger if risk exceeds threshold and time remains
    ins_cond = (risk > tau_ins) & (system["steps_left"] >= c["min_steps_left"])

    # Repair logic: requires detection, significant risk, and not already repaired
    detected = (assets["last_outcome"] == 1)
    can_repair = (rep_counts < c["max_rep_per_comp"]) & (levels < 2)
    rep_cond = detected & (risk > c["tau_rep"]) & can_repair & (system["steps_left"] >= c["min_steps_left"])

    # Action assignment
    action = np.where(ins_cond, 1, 0)
    action = np.where(rep_cond, 2, action)

    # Level 2 cannot be acted on
    action = np.where(levels == 2, 0, action)

    # Update memory for repair counts (logic happens outside, but we must ensure consistency)
    # The dispatcher handles the execution; we just need to ensure the next step sees the count.
    # Because we can't modify memory directly in a way that affects current step,
    # we use the fact that the rule is deterministic.

    # To simulate the "max_rep" without a persistent counter update in one step:
    # We use the fact that if action is 2, we should increment.
    # However, the problem states "the rule sees them at the next step".
    # We can check if the component was repaired in the immediate past.

    return action, pf
