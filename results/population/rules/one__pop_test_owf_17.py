# searched for pop_test_owf_17 alone, 400 calls, Gemma
PARAMS = {
    # name: (value, low, high, scale)
    "tau_ins":       (0.000199, 0.0001, 1.0,    "log"),
    "tau_rep":       (980.0,    0.1,    2000.0, "linear"),
    "tau_det":       (0.0409,   0.001,  1.0,    "log"),
    "e_ins":         (3,        0,      10,     "int"),
    "tau_risk_next": (0.801,    0.0,    1.0,    "linear"),
}

def policy(assets, system, t, memory, c):
    # Probability of failure of the unit given component i's failure
    risk_score = assets["cost_failure"] * assets["importance"] * assets["pf"]

    # Condition for repair: high risk or detected failure, or high risk_next
    detected = (assets["last_outcome"] == 1)
    repair_cond = (risk_score > c["tau_rep"] * assets["cost_repair"]) | \
                   (detected & (risk_score > c["tau_det"] * assets["cost_repair"])) | \
                   (assets["risk_next"] > c["tau_risk_next"] * assets["cost_repair"])

    # Condition for inspection: moderate risk and enough steps left
    inspect_cond = (risk_score > c["tau_ins"] * assets["cost_inspect"]) & \
                    (system["steps_left"] > c["e_ins"])

    # Priority is the risk score (higher risk = higher priority)
    # Action logic: Repair > Inspect > No Action
    action = np.where(repair_cond, 2, np.where(inspect_cond & ~repair_cond, 1, 0))

    return action, risk_score
