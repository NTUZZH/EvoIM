# searched for pop_test_owf_00 alone, 400 calls, Gemma
PARAMS = {
    # name: (value, low, high, scale)
    "num1":       (4,     1,   10,    "int"),
    "num2":       (2,     1,   18,    "int"),
    "h_idx":      (12,    3,   20,    "int"),
    "rep_thresh": (59.6,  0.0, 100.0, "linear"),
    "ins_thresh": (0.595, 0.0, 50.0,  "linear"),
    "risk_min":   (0.144, 0.0, 1.0,   "linear"),
}

def policy(assets, system, t, memory, c):
    # Determine the best available lookahead horizon based on steps left
    h_val = np.where(system["steps_left"] >= c["h_idx"], c["h_idx"], c["num1"])

    # Select corresponding gain and inspection value
    # We use a simple mapping: if h_val is high (12) use 12, else use 3 or 6
    gain = np.where(h_val >= c["num2"], assets["repair_gain_6"], assets["repair_gain_3"])
    val = np.where(h_val >= c["num2"], assets["inspection_value_6"], assets["inspection_value_3"])

    # Net benefit calculations
    # Repair: gain minus shared risk and cost
    net_rep = gain - assets["shared_risk"] - assets["cost_repair"]
    # Inspection: value minus cost
    net_ins = val - assets["cost_inspect"]

    # Decision Logic
    # Repair if net benefit exceeds threshold or if a detection occurred
    do_repair = (net_rep > c["rep_thresh"]) | (assets["last_outcome"] == 1)

    # Inspect if no repair and inspection value is positive and risk is significant
    do_inspect = (net_ins > c["ins_thresh"]) & (~do_repair) & (assets["risk_next"] > c["risk_min"])

    action = np.where(do_repair, 2, np.where(do_inspect, 1, 0))

    # Priority is the probability of failure
    return action, assets["pf"]
