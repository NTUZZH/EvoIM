PARAMS = {
    # name: (value, low, high, scale)
    "tau_ins":   (0.000369, 1e-06,  0.1,  "log"),
    "gap_power": (0.12,     0.0,    3.0,  "linear"),
    "imp_floor": (0.545,    0.001,  3.0,  "log"),
    "tau_rep":   (0.0211,   0.001,  0.5,  "log"),
    "late":      (4.38,     0.01,   30.0, "log"),
    "tau_sys":   (0.00281,  0.0001, 1.0,  "log"),
    "min_gap":   (1,        1,      10,   "int"),
    "end_ins":   (29.0,     0.01,   30.0, "log"),
    "stop":      (4,        1,      10,   "int"),
    "max_ins":   (4,        1,      10,   "int"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    imp = assets["importance"]
    detected = assets["last_outcome"] == 1
    gap = np.maximum(assets["steps_since_inspection"], 1)
    left = system["steps_left"]

    # Screen on the failure probability one step ahead; longer unobserved components rank first
    score = assets["pf_next"] * (imp + c["imp_floor"]) * np.exp(c["gap_power"] * np.log(gap))
    # Information is worth less near the end, because little risk remains to be avoided
    ins_limit = c["tau_ins"] * (1 + c["end_ins"] / left)
    # A recent negative inspection blocks a new one; a detection allows an immediate follow-up
    due = (gap >= c["min_gap"]) | detected
    wanted = due & (score > ins_limit) & (left > c["stop"])
    # Routine inspections are limited per step; follow-ups after a detection are always done
    routine = top(score, c["max_ins"], wanted & ~detected)
    inspect = routine | (wanted & detected)

    # A repair after a detection needs a higher pf near the end of the horizon
    rep_limit = c["tau_rep"] * (1 + c["late"] / left)
    # A component that contributes much to the system risk is repaired even without a new detection
    repair = (detected & (pf > rep_limit)) | (pf * imp > c["tau_sys"])

    action = np.where(inspect, INSPECT, NO_ACTION)
    action = np.where(repair, REPAIR, action)
    return action, pf
