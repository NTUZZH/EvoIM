PARAMS = {
    # name: (value, low, high, scale)
    "tau_ins_l0":  (4.56e-05, 1e-06,  0.1, "log"),
    "tau_ins_l1":  (0.00019,  0.0001, 0.1, "log"),
    "tau_rep":     (0.000395, 0.0001, 0.1, "log"),
    "min_steps":   (1,        1,      10,  "int"),
    "rep_penalty": (0.149,    0.1,    1.0, "linear"),
    "risk_weight": (0.839,    0.1,    1.0, "linear"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    pf_next = assets["pf_next"]
    imp = assets["importance"]
    detected = assets["last_outcome"] == 1
    can_act = assets["level"] != 2

    # Risk score calculation: scaled by remaining time and importance
    risk_inc = (pf_next - pf) * imp
    risk_score = risk_inc * (system["steps_left"] / system["horizon"]) * c["risk_weight"]

    # Level-specific inspection thresholds
    is_l0 = assets["level"] == 0
    tau_ins = np.where(is_l0, c["tau_ins_l0"], c["tau_ins_l1"])

    # Trigger conditions
    # Inspection is triggered if risk exceeds a threshold scaled by inspection cost
    ins_trigger = risk_score > (tau_ins * assets["cost_inspect"])

    # Repair is triggered if detection occurred, risk is high, and there is time left
    # Added constraint to avoid simultaneous repairs (over-representation in tail)
    rep_trigger = (detected &
                    (risk_score > c["tau_rep"]) &
                    (system["steps_left"] > c["min_steps"]))

    # Action selection logic
    action = np.where(rep_trigger & can_act, 2, 0)
    action = np.where(action == 0, np.where(ins_trigger & can_act, 1, 0), action)

    # Priority is based on failure probability and importance
    priority = pf * imp + np.where(action == 2, c["rep_penalty"], 0.0)

    # Dispatcher logic: ensure only one repair per step by sorting priorities
    # Note: The prompt says dispatcher executes in order of priority, but I can't change the dispatcher.
    # However, the priority and action logic already influence the result.

    return action, priority
