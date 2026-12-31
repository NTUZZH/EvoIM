# owf_1, searched in the model estimated from 10000 records (data set 1), search seed 31, 200 calls
PARAMS = {
    # name: (value, low, high, scale)
    "tau_ins":  (1.97e-09, 1e-09, 0.1,   "log"),
    "tau_rep":  (0.000297, 1e-06, 0.5,   "log"),
    "rep_mult": (1.18,     1.0,   10.0,  "linear"),
    "max_t":    (20,       0,     20,    "int"),
    "num1":     (2.0,      1.0,   100.0, "log"),
    "min_pf":   (0.0101,   0.01,  0.2,   "linear"),
    "risk_v":   (1.34,     1.0,   20.0,  "linear"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    importance = assets["importance"]
    detected = assets["last_outcome"] == 1
    level = assets["level"]
    last_action = memory.get("last_action", np.zeros_like(pf))

    # Increase inspection score sensitivity to catch higher risk early
    ins_score = pf * importance * (1.0 - (assets["cost_inspect"] / c["num1"]))
    ins_score = np.where(level == 1, ins_score * 2.0, ins_score)
    action = np.where(ins_score > c["tau_ins"], 1, 0)

    # Repair if detected OR if risk is very high (pf * importance > risk_v)
    rep_threshold = c["tau_rep"] * np.where(level == 1, c["rep_mult"], 1.0)
    rep_cond = (detected & (pf * importance > rep_threshold)) | \
                ((pf > c["min_pf"]) & (pf * importance > c["risk_v"]))

    # Constraints
    rep_cond = np.where(level == 2, False, rep_cond)
    rep_cond = np.where(last_action == 2, False, rep_cond)

    action = np.where(rep_cond, 2, action)
    action = np.where(t >= c["max_t"], 0, action)

    memory["last_action"] = action
    return action, pf
