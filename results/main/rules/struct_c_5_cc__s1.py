PARAMS = {
    # name: (value, low, high, scale)
    "num1":         (5,        1,     15,  "int"),
    "tau_ins":      (0.000122, 1e-05, 0.1, "log"),
    "tau_rep":      (0.000321, 1e-05, 0.5, "log"),
    "pf_sys_limit": (8.46e-07, 0.0,   0.5, "linear"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    imp = assets["importance"]
    pf_sys = system["pf_sys"]
    detected = assets["last_outcome"] == 1

    # Scoring logic to balance the risk of failure vs cost of intervention
    # Importance is the gradient of pf_sys w.r.t. pf of the component
    risk_score = pf * imp

    # Inspection: Trigger if risk score is high or if we have many steps left
    # and the component is important.
    ins_cond = (risk_score > c["tau_ins"]) & (system["steps_left"] > c["num1"])

    # Repair: Only if detected AND the system is in a high-risk state.
    # This prevents the "over-repair" behavior where many components are repaired
    # simultaneously or when the risk is manageable.
    rep_cond = detected & (risk_score > c["tau_rep"]) & (pf_sys > c["pf_sys_limit"])

    # Action selection
    action = np.where(rep_cond, 2, np.where(ins_cond, 1, 0))

    # Priority is pf to ensure higher risk components are handled first
    # (though budget is unlimited, this is good practice)
    return action, pf
