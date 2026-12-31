PARAMS = {
    # name: (value, low, high, scale)
    "rep_thr": (0.000505, 0.0005, 0.3, "log"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    lvl = assets["level"]
    want_rep = (assets["last_outcome"] == 1) & (pf > c["rep_thr"])
    act = np.where(want_rep, REPAIR, INSPECT) * (lvl == 0) * (t > 0)
    return act, pf
