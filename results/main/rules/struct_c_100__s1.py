PARAMS = {
    # name: (value, low, high, scale)
    "num1":          (26,      1,      30,     "int"),
    "tau_ins":       (0.00409, 0.001,  0.5,    "log"),
    "tau_rep":       (0.111,   0.0001, 0.5,    "log"),
    "risk_mult":     (231.0,   0.1,    1000.0, "log"),
    "rep_threshold": (0.496,   0.01,   0.5,    "log"),
    "ins_limit":     (50,      5,      50,     "int"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    importance = assets["importance"]
    detected = assets["last_outcome"] == 1

    # Risk-weighted probability of failure
    risk_score = pf * importance * c["risk_mult"]

    # Action 2 (Repair) if:
    # - A detection occurred and pf is significant
    # - OR the risk score is high (proactive repair to reduce pf_sys)
    action = np.where(detected & (pf > c["tau_rep"]), 2, 0)
    action = np.where(risk_score > c["rep_threshold"], 2, action)

    # Action 1 (Inspect) if:
    # - Component is not already flagged for repair
    # - Risk score is above a threshold
    # - We are not in the very final steps of the horizon
    # - Limited by ins_limit to control inspection costs
    is_early = (t < c["num1"])
    is_top = top(risk_score, c["ins_limit"])
    do_inspect = (action == 0) & (risk_score > c["tau_ins"]) & is_early & is_top

    action = np.where(do_inspect, 1, action)

    # Priority is based on probability of failure
    return action, pf
