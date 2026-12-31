PARAMS = {
    # name: (value, low, high, scale)
    "inspect_risk":  (0.000544, 0.0002, 0.1,  "log"),
    "level1_factor": (18.2,     0.5,    30.0, "log"),
    "look":          (5,        2,      20,   "int"),
    "now":           (0.303,    0.005,  30.0, "log"),
    "lag":           (1.16,     0.0,    5.0,  "linear"),
    "repair_l0":     (0.00276,  0.0001, 0.05, "log"),
    "repair_l1":     (0.00209,  0.0002, 0.2,  "log"),
    "wear":          (0.000148, 1e-06,  0.1,  "log"),
    "again":         (3.55,     0.1,    10.0, "log"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    upper = assets["level"] == 1
    detected = assets["last_outcome"] == 1
    steps_left = system["steps_left"]

    # damage growth per step: from the failure probability and from the expected damage state
    growth = np.maximum(assets["pf_next"] - pf, 0) + c["wear"] * assets["cond_mean"] * assets["cond_mean"]

    # number of future steps in which a repair now still pays off
    ahead_rep = np.clip(steps_left - c["lag"], 0, c["look"])
    # an inspection leads to a repair one step later at the earliest
    ahead_ins = np.clip(steps_left - 1 - c["lag"], 0, c["look"])

    risk_rep = assets["importance"] * (c["now"] * pf + growth * ahead_rep)
    risk_ins = assets["importance"] * (c["now"] * pf + growth * ahead_ins)

    # repair only after a detection, separate threshold for each level
    repair = detected & (risk_rep > np.where(upper, c["repair_l1"], c["repair_l0"]))

    # inspect when the risk is high enough; the threshold changes right after a detection
    limit = c["inspect_risk"] * np.where(upper, c["level1_factor"], 1) * np.where(detected, c["again"], 1)
    inspect = (risk_ins > limit) & (steps_left > 1) & ~repair

    action = np.where(repair, REPAIR, np.where(inspect, INSPECT, NO_ACTION))
    return action, pf
