PARAMS = {
    # name: (value, low, high, scale)
    "repair_pf":   (0.188,    0.05,  0.9,  "log"),
    "repair_imp":  (8.25e-05, 1e-06, 0.1,  "log"),
    "inspect_pf":  (0.00147,  0.001, 0.2,  "log"),
    "inspect_imp": (0.00041,  1e-06, 0.1,  "log"),
    "time_limit":  (26.0,     0.0,   30.0, "linear"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    importance = assets["importance"]

    # High pf and high importance trigger repair
    repair_mask = (pf > c["repair_pf"]) & (importance > c["repair_imp"])

    # Medium pf and moderate importance trigger inspection
    inspect_mask = (pf > c["inspect_pf"]) & (importance > c["inspect_imp"])
    inspect_mask = inspect_mask & (t < c["time_limit"])

    # Order of precedence: Repair > Inspect > No Action
    action = np.full(pf.shape, 0)
    action = np.where(repair_mask, 2, action)
    action = np.where(inspect_mask & ~repair_mask, 1, action)

    return action, pf
