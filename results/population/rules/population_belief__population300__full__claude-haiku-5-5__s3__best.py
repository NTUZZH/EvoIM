# no prices, Haiku, seed 3, best rule c0287, population objective 1.2073, mean normalized cost on the 50 test systems 1.2573
PARAMS = {
    # name: (value, low, high, scale)
    "tau_rep":  (0.224,   1e-06, 10.0,  "log"),
    "tau_det":  (0.00657, 1e-07, 1.0,   "log"),
    "tau_ins":  (0.00047, 1e-07, 1.0,   "log"),
    "lvl_mult": (55.7,    1.0,   100.0, "log"),
    "rep_lvl":  (9.57,    1.0,   10.0,  "log"),
    "decay":    (0.963,   0.0,   1.0,   "linear"),
    "bank_th":  (0.463,   0.01,  100.0, "log"),
    "cap_sqrt": (0.629,   0.1,   10.0,  "log"),
    "acc":      (0.0713,  0.0,   0.5,   "linear"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    imp = assets["importance"]
    left = system["steps_left"]
    lvl1 = assets["level"] == 1
    detected = assets["last_outcome"] == 1
    value = imp * pf * left
    accel = 1 + c["acc"] * assets["steps_since_repair"]
    risk_val = imp * assets["pf_next"] * left * accel
    thr_rep = np.where(detected, c["tau_det"], c["tau_rep"]) * np.where(lvl1, c["rep_lvl"], 1)
    urg = risk_val / thr_rep
    ins_bar = c["tau_ins"] * np.where(lvl1, c["lvl_mult"], 1)
    want_ins = value > ins_bar
    pool = c["decay"] * memory.get("bank", 0) + system_sum(np.minimum(urg, 1))
    open_now = (pool > c["bank_th"]) | (system_max(urg) > 1)
    memory["bank"] = np.where(open_now, 0, pool)
    gate = open_now | (not system["campaign_cost"])
    cap = np.maximum(1, c["cap_sqrt"] * np.sqrt(system["n"]))
    repair = top(urg, cap, (urg > 0.5) & gate)
    inspect = want_ins & ~repair & gate
    action = REPAIR * repair + INSPECT * inspect
    return action, pf
