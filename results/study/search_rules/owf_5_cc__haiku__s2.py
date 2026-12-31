PARAMS = {
    # name: (value, low, high, scale)
    "repair_pf0": (0.0548,   0.005,  0.3,  "log"),
    "detect_pf":  (0.000506, 0.0001, 0.05, "log"),
    "due_pf":     (1.01e-05, 1e-05,  0.01, "log"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    lvl0 = assets["level"] == 0
    detected = (assets["last_outcome"] == 1) & (pf > c["detect_pf"])
    fix = (detected | (pf > c["repair_pf0"])) & lvl0
    # one campaign test for the whole farm: any level-0 damage above the due threshold
    camp = system_max(pf) > c["due_pf"]
    insp = lvl0 & (~fix) & camp
    action = np.where(fix, 2, np.where(insp, 1, 0))
    return action, pf
