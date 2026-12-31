# raw fields, Sonnet, seed 2, best rule c0092, population objective 1.0365, mean normalized cost on the 50 test systems 1.0859
PARAMS = {
    # name: (value, low, high, scale)
    "floor":     (0.00642, 0.0001, 0.5,   "log"),
    "imp_exp":   (0.932,   0.3,    1.0,   "linear"),
    "k_inspect": (1.04,    0.05,   60.0,  "log"),
    "k_repair":  (6.7,     0.05,   400.0, "log"),
    "k_free":    (0.262,   0.05,   400.0, "log"),
    "k_detect":  (0.128,   0.02,   3.0,   "log"),
    "k_camp":    (1.68,    0.02,   60.0,  "log"),
    "end":       (8.7,     0.5,    20.0,  "log"),
}

def policy(assets, system, t, memory, c):
    # value of acting: discounted near the end of the horizon, weighted by the softened unit importance
    fade = np.minimum(1, system["steps_left"] / c["end"])
    weight = np.exp(c["imp_exp"] * np.log(assets["importance"] + c["floor"]))
    value = fade * assets["cost_failure"] * weight * assets["pf_next"]

    # a detection in the previous step lowers both repair thresholds
    repair_base = assets["cost_repair"] * np.where(assets["last_outcome"] == 1, c["k_detect"], 1)
    repair_level = c["k_repair"] * repair_base
    inspect_level = c["k_inspect"] * assets["cost_inspect"]

    # level-0 repairs in a wind farm need no campaign
    free = (system["tolerated"] == 0) & (assets["level"] == 0)
    free_repair = free & (value > c["k_free"] * repair_base)

    # a campaign is opened when the summed excess value of the actions that need it covers its price
    gain_repair = np.maximum(value - repair_level, 0) * ~free
    excess = np.maximum(np.maximum(value - inspect_level, gain_repair), 0) * ~free_repair
    opened = system_sum(excess) >= c["k_camp"] * system["campaign_price"]

    repair = free_repair | (~free & opened & (value > repair_level))
    inspect = opened & (value > inspect_level)

    action = np.where(repair, REPAIR, INSPECT * inspect)
    return action, assets["pf"]
