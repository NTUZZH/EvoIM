# owf_1, searched in the model estimated from 1000 records (data set 1), search seed 31, 200 calls
PARAMS = {
    # name: (value, low, high, scale)
    "tau_ins_0": (1.01e-06, 1e-06, 0.1, "log"),
    "tau_ins_1": (0.0499,   1e-06, 0.1, "log"),
    "tau_rep":   (0.000482, 1e-06, 0.5, "log"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    level = assets["level"]
    detected = assets["last_outcome"] == 1
    importance = assets["importance"]

    # Thresholds based on level
    t_ins = np.where(level == 0, c["tau_ins_0"], c["tau_ins_1"])

    # Logic:
    # Repair if detected and pf > threshold
    rep_req = detected & (pf > c["tau_rep"])

    # Inspect if pf > threshold and not already repairing
    ins_req = (pf > t_ins) & (rep_req == 0)

    # Action selection
    action = np.where(rep_req, 2, np.where(ins_req, 1, 0))

    # Priority is the weighted risk
    priority = pf * importance

    return action, priority
