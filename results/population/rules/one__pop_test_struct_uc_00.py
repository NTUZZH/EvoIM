# searched for pop_test_struct_uc_00 alone, 400 calls, Gemma
PARAMS = {
    # name: (value, low, high, scale)
    "num1":              (3,      1,     10,   "int"),
    "num2":              (4.62,   0.1,   5.0,  "log"),
    "repair_threshold":  (3.15,   0.1,   5.0,  "log"),
    "inspect_threshold": (0.415,  0.1,   5.0,  "log"),
    "risk_weight":       (4.37,   0.1,   5.0,  "log"),
    "tau_ins":           (0.115,  0.001, 10.0, "log"),
    "share":             (0.385,  0.1,   1.0,  "log"),
    "min_pf_repair":     (0.0284, 0.001, 0.5,  "log"),
    "h_idx_1":           (3,      1,     30,   "int"),
    "h_idx_2":           (30,     1,     30,   "int"),
    "h_idx_3":           (27,     1,     30,   "int"),
}

def policy(assets, system, t, memory, c):
    # Dynamic horizon selection
    h_idx = np.where(system["steps_left"] > c["h_idx_3"], c["num1"],
            np.where(system["steps_left"] > c["h_idx_2"], 2,
            np.where(system["steps_left"] > c["h_idx_1"], 1, 0)))

    # Select corresponding gain and inspection value arrays
    gain = np.where(h_idx == 0, assets["repair_gain_3"],
            np.where(h_idx == 1, assets["repair_gain_6"],
            np.where(h_idx == 2, assets["repair_gain_12"], assets["repair_gain_all"])))

    val = np.where(h_idx == 0, assets["inspection_value_3"],
            np.where(h_idx == 1, assets["inspection_value_6"],
            np.where(h_idx == 2, assets["inspection_value_12"], assets["inspection_value_all"])))

    # Benefit calculations
    net_repair = gain - c["repair_threshold"] * assets["cost_repair"]
    net_inspect = val - c["inspect_threshold"] * assets["cost_inspect"]

    # Inspection eligibility: Importance weighted by pf vs a dynamic threshold
    importance_score = assets["cost_failure"] * assets["importance"] * assets["pf"]
    threshold_ins = c["tau_ins"] * assets["cost_inspect"]
    eligible_ins = (net_inspect > 0) & (importance_score > threshold_ins)

    # Ranking for inspection
    count = np.maximum(1, np.round(c["share"] * system["n"]).astype(int))
    inspect_mask = top(importance_score, count, eligible_ins)

    # Repair logic: trigger if net benefit is positive or risk is accelerating significantly
    # We ensure pf is above a minimum to avoid wasting repairs on "new" components
    repair_trigger = (net_repair > 0) | (assets["risk_next"] > assets["risk_wait_all"] * c["risk_weight"])
    repair_trigger = np.where(repair_trigger & (assets["pf"] < c["min_pf_repair"]), False, repair_trigger)

    # Force repair if risk next is extreme (catastrophic failure prevention)
    force_repair = assets["risk_next"] > assets["risk_wait_all"] * c["num2"]
    repair_trigger = np.where(force_repair & (assets["pf"] >= c["min_pf_repair"]), True, repair_trigger)

    # Action hierarchy: Repair > Inspect > No Action
    action = np.where(repair_trigger, 2, np.where(inspect_mask, 1, 0))

    return action, assets["pf"]
