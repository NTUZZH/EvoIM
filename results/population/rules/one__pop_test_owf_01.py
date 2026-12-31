# searched for pop_test_owf_01 alone, 400 calls, Gemma
PARAMS = {
    # name: (value, low, high, scale)
    "tau_ins": (0.0832, 0.001,  10.0,   "log"),
    "tau_rep": (413.0,  0.01,   1000.0, "log"),
    "tau_det": (0.147,  0.0001, 10.0,   "log"),
    "e_rep":   (0,      0,      5,      "int"),
    "e_ins":   (5,      0,      5,      "int"),
}

def policy(assets, system, t, memory, c):
    # Risk level based on importance and failure probability
    risk_val = assets["cost_failure"] * assets["importance"] * assets["pf"]
    left = system["steps_left"]

    # Detection logic
    detected = (assets["last_outcome"] == 1)

    # Net repair gain adjusted for shared risk
    net_repair_gain = assets["repair_gain_all"] - assets["shared_risk"]

    # Repair decision:
    # Trigger repair if detected and risk is significant,
    # OR if the net repair gain is very high (mitigates risk cost),
    # OR if the importance-weighted risk is extremely high.
    repair = (detected & (risk_val > c["tau_det"] * assets["cost_repair"]) & (left > c["e_rep"])) | \
              (net_repair_gain > c["tau_rep"]) & (left > c["e_rep"]) | \
              (risk_val > c["tau_rep"] * assets["cost_repair"])

    # Inspection decision:
    # Inspect if risk is high and we have time, and we aren't repairing.
    inspect = (risk_val > c["tau_ins"] * assets["cost_inspect"]) & \
               (left > c["e_ins"]) & ~repair

    # Action mapping: 0: NO_ACTION, 1: INSPECT, 2: REPAIR
    action = np.where(repair, 2, np.where(inspect, 1, 0))

    return action, risk_val
