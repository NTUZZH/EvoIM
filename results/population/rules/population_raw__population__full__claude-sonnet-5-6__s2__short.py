# raw fields, Sonnet, seed 2, short rule c0094, population objective 1.0453, mean normalized cost on the 50 test systems 1.0936
PARAMS = {
    # name: (value, low, high, scale)
    "floor":     (0.00643, 0.0001, 0.5,   "log"),
    "k_inspect": (0.801,   0.05,   30.0,  "log"),
    "k_repair":  (0.268,   0.05,   200.0, "log"),
    "k_camp":    (0.619,   0.02,   30.0,  "log"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    # value of acting: risk one step ahead, fading in the last half of the horizon
    fade = np.minimum(1, 2 * system["steps_left"] / system["horizon"])
    value = fade * assets["cost_failure"] * (assets["importance"] + c["floor"]) * assets["pf_next"]

    # after a detection the repair threshold is doubled, because pf already carries the evidence
    detected = assets["last_outcome"] == 1
    repair_level = c["k_repair"] * assets["cost_repair"] * (1 + detected)
    inspect_level = c["k_inspect"] * assets["cost_inspect"]

    # a campaign is opened only when the value above the lowest thresholds covers its price
    excess = np.maximum(value - np.minimum(repair_level, inspect_level), 0)
    opened = system_sum(excess) >= c["k_camp"] * system["campaign_price"]

    repair = opened & (value > repair_level)
    inspect = opened & (value > inspect_level)

    # repair takes precedence over inspection
    action = np.maximum(REPAIR * repair, INSPECT * inspect)
    return action, pf
