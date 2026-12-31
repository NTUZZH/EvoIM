# cost units, Haiku, seed 1, best rule c0247, population objective 1.0583, mean normalized cost on the 50 test systems 1.1097
PARAMS = {
    # name: (value, low, high, scale)
    "tau_ins": (1.28,  0.001,  1000.0, "log"),
    "tau_det": (71.0,  0.0001, 100.0,  "log"),
    "tau_rep": (73.7,  0.01,   1000.0, "log"),
    "vgain":   (11.8,  0.01,   100.0,  "log"),
    "gate":    (0.341, 0.01,   100.0,  "log"),
    "e_ins":   (4,     0,      7,      "int"),
    "u":       (1.11,  0.03,   30.0,   "log"),
    "v":       (0.374, 0.0,    5.0,    "linear"),
    "w":       (26.5,  0.01,   100.0,  "log"),
    "rho":     (1.01,  0.05,   20.0,   "log"),
}

def policy(assets, system, t, memory, c):
    level = assets["cost_failure"] * assets["importance"] * assets["pf"]
    score = level + c["v"] * assets["risk_wait_3"]
    left = system["steps_left"]
    detected = assets["last_outcome"] == 1
    avoided = assets["repair_gain_3"] - assets["shared_risk"]
    urgent = (score > c["tau_rep"] * assets["cost_repair"]) | (assets["risk_next"] > c["u"] * assets["cost_repair"]) | (avoided > c["rho"] * assets["cost_repair"])
    repair_b = (detected | (avoided > c["w"] * assets["cost_repair"])) & (score > c["tau_det"] * assets["cost_repair"]) & ~urgent
    worth_ins = (score > c["tau_ins"] * assets["cost_inspect"]) | (assets["inspection_value_6"] > c["vgain"] * assets["cost_inspect"])
    cand_ins = worth_ins & ~repair_b & ~urgent & (left > c["e_ins"])
    batch = repair_b | cand_ins | urgent
    value = system_sum(np.where(batch, level, 0))
    gate_open = value > c["gate"] * system["campaign_price"]
    repair = urgent | (repair_b & gate_open)
    inspect = cand_ins & gate_open
    action = np.where(repair, 2, np.where(inspect, 1, 0))
    return action, assets["pf"]
