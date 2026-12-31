# struct_uc_5, searched in the model estimated from 1000 records (data set 1), search seed 31, 200 calls
PARAMS = {
    # name: (value, low, high, scale)
    "tau_ins":    (0.0022, 1e-06, 0.5, "log"),
    "tau_rep":    (0.0567, 1e-06, 0.5, "log"),
    "imp_weight": (0.071,  0.0,   1.0, "linear"),
    "time_decay": (0.0113, 0.0,   1.0, "linear"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    importance = assets["importance"]
    detected = assets["last_outcome"] == 1

    # Adjust thresholds based on importance and time
    # High importance lowers the threshold for action
    adj_ins = c["tau_ins"] / (1.0 + importance * c["imp_weight"])
    adj_rep = c["tau_rep"] / (1.0 + importance * c["imp_weight"])

    # Time factor to reduce inspection frequency as time progresses
    time_mod = (t / system["horizon"]) * (1.0 - c["time_decay"])
    adj_ins = adj_ins * (1.0 + time_mod)

    # Determine action
    # 1. Repair if detected and pf is above a base threshold
    # 2. Inspect if not repaired and pf is above a dynamic threshold
    # 3. No action otherwise
    action = np.where(detected & (pf > adj_rep), 2, 0)
    action = np.where(action == 0, np.where(pf > adj_ins, 1, 0), action)

    return action, pf
