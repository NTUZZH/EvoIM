# cost units, EvoIM-12B, seed 3, best rule c0220, population objective 1.1143, mean normalized cost on the 50 test systems 1.1487
PARAMS = {
    # name: (value, low, high, scale)
    "a":         (2.66,    0.1,    20.0, "log"),
    "b":         (1.38,    0.01,   10.0, "log"),
    "c":         (0.862,   0.0,    1.0,  "linear"),
    "look":      (1,       0,      3,    "int"),
    "min_t":     (1,       1,      30,   "int"),
    "min_level": (0,       0,      1,    "int"),
    "tau_rep":   (0.00108, 0.0001, 0.1,  "log"),
    "max_rep":   (8,       1,      10,   "int"),
}

def policy(assets, system, t, memory, c):
    gain = assets["repair_gain_3"]
    if c["look"] == 1:
        gain = assets["repair_gain_6"]
    if c["look"] == 2:
        gain = assets["repair_gain_12"]
    if c["look"] > 2:
        gain = assets["repair_gain_all"]
    value = assets["inspection_value_3"]
    if c["look"] == 1:
        value = assets["inspection_value_6"]
    if c["look"] == 2:
        value = assets["inspection_value_12"]
    if c["look"] > 2:
        value = assets["inspection_value_all"]

    # Repair logic: trigger if gain exceeds cost and pf is above threshold
    net_repair = np.maximum(gain - c["a"] * assets["cost_repair"], 0)
    rep_req = (net_repair > 0) & (assets["pf"] > c["tau_rep"])

    # Inspection logic: only if not repairing
    net_inspect = np.where(rep_req, 0, np.maximum(value - c["b"] * assets["cost_inspect"], 0))

    # Periodic check and level constraint
    due = (t > c["min_t"]) & (system["steps_left"] > 1)
    is_active = (assets["level"] >= c["min_level"])
    worth = system_sum(net_repair + net_inspect) > c["c"] * system["campaign_price"]

    # Initial action selection
    action = np.where(rep_req, 2, np.where(net_inspect > 0, 1, 0))
    action = np.where(due & is_active, action, 0)

    # Limit concurrent repairs to minimize shared_risk and campaign costs
    rep_score = np.where(rep_req, assets["pf"] * assets["importance"], -1.0)
    is_top_rep = top(rep_score, c["max_rep"])
    action = np.where(rep_req & ~is_top_rep, 0, action)

    return np.where(worth, action, 0), gain + value
