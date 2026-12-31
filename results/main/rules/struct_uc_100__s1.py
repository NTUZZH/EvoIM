PARAMS = {
    # name: (value, low, high, scale)
    "rep_thresh": (0.215,  0.01,  0.99, "log"),
    "ins_thresh": (0.0378, 0.001, 0.5,  "log"),
    "imp_scale":  (16.7,   0.1,   20.0, "linear"),
    "step_limit": (25.6,   1.0,   30.0, "linear"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    importance = assets["importance"]
    detected = assets["last_outcome"] == 1
    steps_since_ins = assets["steps_since_inspection"]

    # Risk estimate combining current failure probability and system importance
    risk = pf * (1.0 + importance * c["imp_scale"])

    # Action initialization
    action = np.zeros(pf.shape, dtype=int)

    # Repair if a detection occurred and the component is significant,
    # or if the failure probability is critically high.
    repair_cond = (detected & (risk > c["rep_thresh"])) | (pf > 0.5)
    action = np.where(repair_cond, 2, action)

    # Inspect if no action is taken, the risk-importance score is high,
    # and we haven't reached the end of the horizon.
    ins_score = risk * (1.0 + steps_since_ins * 0.5) * (1.0 + importance)
    inspect_cond = (action == 0) & (ins_score > c["ins_thresh"]) & (t < c["step_limit"])
    action = np.where(inspect_cond, 1, action)

    return action, pf
