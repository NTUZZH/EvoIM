# no prices, Haiku, seed 2, best rule c0257, population objective 1.1882, mean normalized cost on the 50 test systems 1.3882
PARAMS = {
    # name: (value, low, high, scale)
    "tau_rep":    (0.434,    0.0001, 0.5,  "log"),
    "tau_det":    (0.0433,   1e-06,  0.3,  "log"),
    "tau_ins":    (0.000343, 1e-06,  0.1,  "log"),
    "tau_sweep":  (1.29e-06, 1e-06,  0.1,  "log"),
    "sys_trig":   (0.000255, 1e-05,  0.5,  "log"),
    "share":      (0.361,    0.01,   1.0,  "log"),
    "sweep_gain": (2.14,     0.0,    3.0,  "linear"),
    "e_rep":      (0,        0,      15,   "int"),
    "e_ins":      (3,        0,      7,    "int"),
    "tau_risk":   (0.0995,   1e-06,  0.1,  "log"),
    "tau_val":    (0.0641,   0.0001, 5.0,  "log"),
    "tau_hot":    (0.0643,   0.01,   10.0, "log"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    imp = assets["importance"]
    ps = system["pf_sys"]
    left = system["steps_left"]
    detected = assets["last_outcome"] == 1
    risk = pf * imp
    risk_left = risk * left
    growth = (assets["pf_next"] - pf) * imp
    active = ps > c["sys_trig"]
    worth = risk_left > c["tau_val"]
    repair = ((pf > c["tau_rep"]) & worth & (left > c["e_rep"])) | (detected & (pf > c["tau_det"]) & active)
    hot = active & ~repair & (risk_left > c["tau_hot"]) & (left > c["e_rep"])
    repair = repair | hot
    grow_pool = active & ~repair & (pf > c["tau_ins"]) & (growth > c["tau_risk"]) & (left > c["e_rep"]) & worth
    repair = repair | grow_pool
    pool = active & ~repair & (pf > c["tau_ins"]) & (left > c["e_ins"])
    count = np.maximum(1, c["share"] * system["n"])
    inspect = top(risk, count, pool)
    if system["campaign_cost"]:
        busy = system_max(np.where(repair | inspect, 1, 0)) > 0
        sweep_pool = active & ~repair & ~inspect & (pf > c["tau_sweep"]) & (left > c["e_ins"]) & busy
        extra = np.maximum(1, c["share"] * system["n"] * c["sweep_gain"])
        inspect = inspect | top(risk, extra, sweep_pool)
    action = np.where(repair, REPAIR, np.where(inspect, INSPECT, NO_ACTION))
    return action, pf
