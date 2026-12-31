PARAMS = {
    # name: (value, low, high, scale)
    "score_mult":     (26.6,     10.0,   10000.0, "log"),
    "ins_threshold":  (0.000382, 0.0001, 0.5,     "log"),
    "rep_pf_min":     (0.0347,   0.0,    1.0,     "linear"),
    "min_steps_left": (5,        1,      30,      "int"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    pf_next = assets["pf_next"]
    importance = assets["importance"]
    steps_left = system["steps_left"]
    last_outcome = assets["last_outcome"]

    # Calculate a score for risk
    score = pf * importance * c["score_mult"]

    # Decision logic
    # Repair if detected and pf_next is high enough
    should_repair = (last_outcome == 1) & (pf_next > c["rep_pf_min"])

    # Inspect if score is high and time remains
    should_inspect = (score > c["ins_threshold"]) & (steps_left > c["min_steps_left"])

    # Action codes: NO_ACTION = 0, INSPECT = 1, REPAIR = 2
    action = np.where(should_repair, 2, 0)
    action = np.where((action == 0) & should_inspect, 1, action)

    # Priority is pf * importance
    priority = pf * importance

    return action, priority
