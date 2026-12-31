# owf_1, searched in the model estimated from 1000 records (data set 1), search seed 32, 200 calls
PARAMS = {
    # name: (value, low, high, scale)
    "tau_ins_0":     (1.01e-06, 1e-06, 0.1,  "log"),
    "tau_ins_1":     (0.496,    0.01,  0.5,  "log"),
    "tau_rep_0":     (0.000163, 1e-06, 0.5,  "log"),
    "tau_rep_1":     (0.00891,  1e-06, 0.5,  "log"),
    "risk_mult":     (7.1,      0.1,   10.0, "linear"),
    "imp_scale":     (0.94,     0.0,   1.0,  "linear"),
    "min_pf_repair": (0.000354, 1e-05, 0.1,  "log"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    level = assets["level"]
    detected = (assets["last_outcome"] == 1)
    importance = assets["importance"]

    # prev_repaired is 1.0 if repaired last step, 0.0 otherwise
    prev_repaired = memory.get("prev_repaired", np.zeros_like(pf))

    base_ins = np.where(level == 0, c["tau_ins_0"], c["tau_ins_1"])
    base_rep = np.where(level == 0, c["tau_rep_0"], c["tau_rep_1"])

    ins_thresh = base_ins * (1.0 - importance * c["imp_scale"])
    rep_thresh = base_rep * (1.0 - importance * c["imp_scale"])

    # Logic:
    # 1. Repair if detected, pf is high enough, and we didn't just repair it
    # Using (1.0 - prev_repaired) > 0 to avoid the bitwise ~ operator on floats/ints
    repair_cond = detected & (pf > rep_thresh) & (pf > c["min_pf_repair"]) & ((1.0 - prev_repaired) > 0)

    # 2. Inspect if not repairing and pf is above threshold
    inspect_cond = (repair_cond == 0) & (pf > ins_thresh) & ((1.0 - prev_repaired) > 0)

    action = np.where(repair_cond, 2, np.where(inspect_cond, 1, 0))

    # Level 2 is not actionable
    action = np.where(level == 2, 0, action)

    # Update memory for next step
    memory["prev_repaired"] = (action == 2).astype(np.float64)

    # Priority: higher pf and higher importance get addressed first
    priority = pf * importance * c["risk_mult"]

    return action, priority
