PARAMS = {
    # name: (value, low, high, scale)
    "num1":          (0.0498,  0.01,  1.0,  "log"),
    "ins_th":        (0.00146, 1e-05, 0.1,  "log"),
    "rep_th":        (0.463,   0.01,  0.5,  "log"),
    "growth_mult":   (4.94,    0.5,   5.0,  "linear"),
    "horizon_limit": (16,      10,    20,   "int"),
    "risk_weight":   (12.9,    1.0,   20.0, "linear"),
    "level_mult":    (9.69,    1.0,   10.0, "linear"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    pf_next = assets["pf_next"]
    importance = assets["importance"]
    level = assets["level"]
    last_out = assets["last_outcome"]
    cost_ins = assets["cost_inspect"]

    # Risk growth calculation
    risk_growth = (pf_next - pf) * c["growth_mult"]

    # Inspection logic
    ins_score = (pf_next * importance * c["risk_weight"]) / (cost_ins + c["num1"])
    ins_thresh = c["ins_th"] * (1.0 + level * (c["level_mult"] - 1.0))
    ins_cond = (t < c["horizon_limit"]) & (ins_score > ins_thresh)

    # Repair logic: more proactive on pf_next to mitigate risk cost
    rep_mask = (last_out == 1) | (pf_next * importance > c["rep_th"])
    rep_mask = rep_mask & (level < 2) & (t < (system["horizon"] - 1))

    # Determine actions
    action = np.where(rep_mask, 2, 0)
    action = np.where((action == 0) & ins_cond & (level < 2), 1, action)

    # Priority is weighted by failure probability and importance
    priority = pf * importance
    return action, priority
