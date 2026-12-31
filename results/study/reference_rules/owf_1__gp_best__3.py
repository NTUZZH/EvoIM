# setting owf_1, cost 24.6122 (standard error 0.091) on the fresh episodes
PARAMS = {
    # name: (value, low, high, scale)
    "cost_repair_1": (16,      9,     30,    "int"),
    "pf_next_1":     (0.256,   2e-07, 0.386, "log"),
    "cost_repair_2": (23,      9,     30,    "int"),
    "importance_1":  (0.66,    0.622, 1.0,   "linear"),
    "pf_next_2":     (0.00208, 2e-07, 0.386, "log"),
}

def policy(assets, system, t, memory, c):
    cost_repair = assets["cost_repair"]
    pf_next = assets["pf_next"]
    importance = assets["importance"]
    level = assets["level"]
    pf = assets["pf"]
    action = np.full(pf.shape, NO_ACTION)
    inspect = np.logical_not(cost_repair > c["cost_repair_1"]) | ((pf_next > c["pf_next_1"]) | np.logical_not(cost_repair > c["cost_repair_2"]))
    action = np.where(inspect, INSPECT, action)
    repair = (importance > c["importance_1"]) & ((pf_next > c["pf_next_2"]) & np.logical_not(level == 1))
    action = np.where(repair, REPAIR, action)
    return action, pf
