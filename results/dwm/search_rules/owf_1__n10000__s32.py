# owf_1, searched in the model estimated from 10000 records (data set 1), search seed 32, 200 calls
PARAMS = {
    # name: (value, low, high, scale)
    "tau_ins_0":    (1e-06,    1e-06, 0.1, "log"),
    "tau_ins_1":    (0.0676,   1e-06, 0.1, "log"),
    "tau_rep":      (0.000334, 1e-06, 0.5, "log"),
    "rep_cooldown": (1,        1,     10,  "int"),
    "max_repair_t": (19,       0,     19,  "int"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    pf_next = assets["pf_next"]
    level = assets["level"]
    mask_actable = (level != 2)

    t_ins = np.where(level == 0, c["tau_ins_0"], c["tau_ins_1"])

    # Repair logic: only if detected, cooldown passed, and pf is high enough to justify risk
    is_detected = (assets["last_outcome"] == 1)
    can_repair = (assets["steps_since_repair"] >= c["rep_cooldown"]) & \
                  (t < c["max_repair_t"]) & \
                  (pf > c["tau_rep"])
    repair_action = np.where(is_detected & mask_actable & can_repair, 2, 0)

    # Inspection logic: use pf_next to anticipate risk growth and avoid inspecting components already being repaired
    should_inspect = (pf_next > t_ins) & \
                      mask_actable & \
                      (assets["steps_since_repair"] >= c["rep_cooldown"]) & \
                      (repair_action == 0)

    inspect_action = np.where(should_inspect, 1, 0)

    action = np.where(repair_action == 2, 2, inspect_action)
    priority = pf * assets["importance"]

    return action, priority
