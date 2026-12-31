PARAMS = {
    # name: (value, low, high, scale)
    "num1":            (0.895,   0.01,   1.0, "log"),
    "num2":            (0.0388,  0.01,   1.0, "log"),
    "tau_ins":         (0.00158, 0.0001, 0.1, "log"),
    "tau_rep":         (0.00218, 0.001,  0.1, "log"),
    "tau_imp":         (0.239,   0.01,   0.5, "linear"),
    "rep_weight":      (0.974,   0.5,    5.0, "linear"),
    "tau_ins_lvl1":    (0.183,   0.01,   0.2, "log"),
    "imp_min_ins":     (0.463,   0.0,    1.0, "linear"),
    "rep_weight_lvl1": (1.87,    0.1,    2.0, "linear"),
    "rep_pf_next_w":   (0.926,   0.1,    1.0, "linear"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    pf_next = assets["pf_next"]
    importance = assets["importance"]
    detected = assets["last_outcome"] == 1
    lvl = assets["level"]

    ins_thresh = np.where(lvl == 1, c["tau_ins_lvl1"], c["tau_ins"])
    ins_score = (pf * c["num1"]) + (importance * c["num2"])
    ins_cond = (ins_score > ins_thresh) & (importance > c["imp_min_ins"])

    weight = np.where(lvl == 1, c["rep_weight_lvl1"], c["rep_weight"])
    # Increased tau_rep significantly to reduce excessive repairs
    rep_cond = detected & ((pf + pf_next * c["rep_pf_next_w"]) > c["tau_rep"]) & (importance * weight > c["tau_imp"])

    action = np.where(rep_cond, 2, np.where(ins_cond, 1, 0))
    return action, pf
