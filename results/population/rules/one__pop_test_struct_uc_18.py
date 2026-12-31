# searched for pop_test_struct_uc_18 alone, 400 calls, Gemma
PARAMS = {
    # name: (value, low, high, scale)
    "tau_ins":         (0.00266, 0.001,  1000.0, "log"),
    "tau_rep":         (9.46,    0.01,   1000.0, "log"),
    "tau_det":         (6.43,    0.0001, 100.0,  "log"),
    "e_rep":           (8,       0,      15,     "int"),
    "e_ins":           (4,       0,      7,      "int"),
    "share":           (0.394,   0.01,   1.0,    "log"),
    "period":          (1,       1,      5,      "int"),
    "rep_gain_thresh": (2.09,    0.0,    20.0,   "linear"),
    "risk_weight":     (9.91,    0.0,    10.0,   "linear"),
}

def policy(assets, system, t, memory, c):
    level = assets["cost_failure"] * assets["importance"] * assets["pf"]
    left = system["steps_left"]
    detected = assets["last_outcome"] == 1

    # Use net repair gain logic to lower repair costs
    adj_gain = assets["repair_gain_3"] - assets["shared_risk"] - c["risk_weight"] * assets["risk_next"]
    repair_gain_cond = adj_gain > c["rep_gain_thresh"] * assets["cost_repair"]

    repair = (detected & (level > c["tau_det"] * assets["cost_repair"]) & (left > c["e_rep"])) | \
              (level > c["tau_rep"] * assets["cost_repair"]) | repair_gain_cond

    due = (left > c["e_ins"]) & (t % c["period"] == 0)
    count = max(1, c["share"] * system["n"])
    inspect = top(level, count, (level > c["tau_ins"] * assets["cost_inspect"]) & ~repair) & due

    action = np.where(repair, 2, np.where(inspect, 1, 0))
    return action, level
