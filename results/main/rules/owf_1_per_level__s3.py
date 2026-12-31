PARAMS = {
    # name: (value, low, high, scale)
    "tau_ins":   (0.000253, 0.0001, 0.1,   "log"),
    "tau_rep":   (0.000303, 0.0001, 0.1,   "log"),
    "min_steps": (2,        1,      10,    "int"),
    "l1_mult":   (21.2,     1.0,    100.0, "linear"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    pf_next = assets["pf_next"]
    imp = assets["importance"]
    last_outcome = assets["last_outcome"]
    level = assets["level"]
    is_actionable = (level < 2)
    steps_left = system["steps_left"]

    # Dynamic threshold for level 0 and 1
    ins_thresh = np.where(level == 1, c["tau_ins"] * c["l1_mult"], c["tau_ins"])

    # Inspection: focus on risk and time left, only if not just detected
    # Use pf_next to anticipate risk increase
    inspect_cond = (pf_next * imp > ins_thresh) & \
                    (steps_left > c["min_steps"]) & \
                    (last_outcome != 1) & \
                    is_actionable

    # Repair: strictly requires detection, high probability, and enough time left
    repair_cond = (last_outcome == 1) & \
                   (pf > c["tau_rep"]) & \
                   (steps_left > c["min_steps"]) & \
                   is_actionable

    # Decision: Repair takes precedence
    action = np.where(repair_cond, 2, np.where(inspect_cond, 1, 0))
    action = np.where(is_actionable, action, 0)

    # Priority based on expected risk increase
    priority = pf_next * imp

    return action, priority
