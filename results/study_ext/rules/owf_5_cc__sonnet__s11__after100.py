PARAMS = {
    # name: (value, low, high, scale)
    "risk":   (1780.0, 200.0, 5000.0, "log"),
    "p2":     (0.0264, 0.001, 0.1,    "log"),
    "info":   (22.7,   0.01,  300.0,  "log"),
    "camp":   (1.12,   0.01,  50.0,   "log"),
    "late":   (0.088,  0.001, 30.0,   "log"),
    "hazard": (85.8,   0.1,   3000.0, "log"),
    "pay":    (0.791,  0.001, 30.0,   "log"),
    "extra":  (5.73,   0.001, 20.0,   "log"),
}

def policy(assets, system, t, memory, c):
    pf, nxt, left = assets["pf"], assets["pf_next"], system["steps_left"]
    x0, n1 = nxt[:, 0::2], nxt[:, 1::2]
    ci0, ci1 = assets["cost_inspect"][:, 0::2], assets["cost_inspect"][:, 1::2]
    # level 2 is not observed: its failure probability grows roughly with the cube of time
    x, y = t / system["horizon"], (t + 1) / system["horizon"]
    q2 = 1 - c["p2"] * y * y * y
    s = 1 - (1 - pf[:, 0::2]) * (1 - pf[:, 1::2]) * (1 - c["p2"] * x * x * x)
    # charged risk of each choice, with level 0 kept or renewed
    v_keep = 1 - (1 - x0) * (1 - n1) * q2
    v_fix = 1 - (1 - n1) * q2
    v_0 = 1 - (1 - x0) * (1 - x0) * (1 - x0)
    v_1 = 1 - (1 - n1) * (1 - n1) * (1 - n1)
    j_keep = c["risk"] * np.where(v_keep >= s, v_keep - s, v_keep)
    j_fix = c["risk"] * np.where(v_fix >= s, v_fix - s, v_fix)
    r_0 = c["risk"] * np.where(v_0 >= s, v_0 - s, v_0)
    r_1 = c["risk"] * np.where(v_1 >= s, v_1 - s, v_1)
    # repair after a detection when the saved charge plus the remaining hazard justify it
    saving = np.minimum(np.minimum(j_keep, r_0 + ci0), r_1 + ci1) - np.minimum(j_fix, r_1 + ci1)
    worth = (np.maximum(saving, 0) + c["hazard"] * pf[:, 0::2]) * left
    rep0 = (assets["last_outcome"][:, 0::2] == 1) & (worth > c["pay"] * assets["cost_repair"][:, 0::2])
    # best inspection choice of each turbine, including the value of information
    cost0 = ci0 - c["info"] * np.where(rep0, 0, x0) * left
    cost1 = ci1 - c["info"] * n1 * left
    j_none = np.where(rep0, j_fix, j_keep)
    j_0 = np.where(rep0, j_none + c["risk"], r_0 + cost0)
    j_1 = r_1 + cost1
    j_both = np.where(rep0, j_none + c["risk"], r_1 + cost0 + cost1)
    best = np.minimum(np.minimum(j_none, j_0), np.minimum(j_1, j_both))
    gain = j_none - best
    # one common campaign; the required gain changes toward the end of the horizon
    go = np.sum(gain, axis=1, keepdims=True) > c["camp"] * (1 + c["late"] / left)
    ins1 = go & (gain > 0) & ((j_1 == best) | (j_both == best))
    # in a paid campaign, also take level 0 inspections that are nearly worthwhile
    near = (j_none - j_0 > -c["extra"]) & ~ins1
    ins0 = go & ~rep0 & (((gain > 0) & ((j_0 == best) | (j_both == best))) | near)
    action = np.zeros(pf.shape)
    action[:, 0::2] = np.where(rep0, REPAIR, np.where(ins0, INSPECT, NO_ACTION))
    action[:, 1::2] = np.where(ins1, INSPECT, NO_ACTION)
    return action, pf
