PARAMS = {
    # name: (value, low, high, scale)
    "per":      (2,        1,     20,  "int"),
    "batch":    (7,        0,     10,  "int"),
    "rep_base": (5.06e-05, 1e-06, 0.5, "log"),
}

def policy(assets, system, t, memory, c):
    since = assets["steps_since_inspection"]
    lvl0 = assets["level"] == 0
    # one campaign per step when some level-0 component is due
    campaign = np.any(since >= c["per"], axis=1, keepdims=True)
    # inspect level-0 components that are due or nearly due inside an open campaign
    ins = lvl0 & campaign & (since >= c["per"] - c["batch"])
    # repair level-0 components after a detection when their risk is above a cost-scaled threshold
    rep = (assets["last_outcome"] == 1) & (assets["pf"] > c["rep_base"] * assets["cost_repair"])
    action = np.where(rep, 2, np.where(ins, 1, 0))
    return action, assets["pf"]
