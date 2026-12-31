PARAMS = {
    # name: (value, low, high, scale)
    "tau_ins":    (0.000154, 1e-06, 0.5, "log"),
    "tau_rep":    (0.0248,   1e-06, 0.5, "log"),
    "min_pf_sys": (9.69e-05, 0.0,   1.0, "linear"),
    "min_imp":    (0.000209, 0.0,   1.0, "linear"),
    "time_limit": (25,       1,     30,  "int"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    pf_sys = system["pf_sys"]
    importance = assets["importance"]
    detected = assets["last_outcome"] == 1

    # Higher thresholds to reduce frequency of actions and thus campaign costs
    action = np.where((pf > c["tau_ins"]) &
                       (pf_sys > c["min_pf_sys"]) &
                       (importance > c["min_imp"]) &
                       (t < c["time_limit"]), 1, 0)

    # Repair only if detected and pf is very high to minimize unnecessary campaign costs
    action = np.where(detected & (pf > c["tau_rep"]), 2, action)

    return action, pf
