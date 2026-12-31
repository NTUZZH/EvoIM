PARAMS = {
    # name: (value, low, high, scale)
    "pf_rep_thresh": (0.0697,  0.01,  0.9,   "log"),
    "pf_ins_thresh": (0.00676, 0.001, 0.2,   "log"),
    "risk_mult":     (23.1,    0.1,   100.0, "log"),
    "time_limit":    (0.829,   0.1,   1.0,   "linear"),
    "min_pf_repair": (0.198,   0.001, 0.5,   "log"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    pf_next = assets["pf_next"]
    importance = assets["importance"]
    last_outcome = assets["last_outcome"]

    # Risk score based on potential failure impact
    risk_score = pf_next * importance * c["risk_mult"]

    # Repair logic: repair if high risk or if a detection occurred on a high-failure component
    # Reducing the repair frequency to lower costs and avoid over-repairing
    do_repair = (risk_score > c["pf_rep_thresh"]) | ((last_outcome == 1) & (pf > c["min_pf_repair"]))

    # Inspection logic: inspect if failure probability is rising but not yet critical
    # Limit inspections to the first 70% of the horizon to save costs
    do_inspect = (pf > c["pf_ins_thresh"]) & (~do_repair) & (t < system["horizon"] * c["time_limit"])

    # Action assignment
    # Action codes: NO_ACTION = 0, INSPECT = 1, REPAIR = 2
    action = np.zeros(pf.shape, dtype=int)
    action = np.where(do_repair, 2, action)
    action = np.where(do_inspect, 1, action)

    # Priority is the risk score to ensure the dispatcher handles the most critical components first
    priority = risk_score

    return action, priority
