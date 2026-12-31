PARAMS = {
    # name: (value, low, high, scale)
    "w1":          (0.207,   0.0,  0.8, "linear"),
    "w2":          (1.35,    0.1,  1.8, "linear"),
    "traffic_exp": (2.47,    0.0,  2.5, "linear"),
    "threshold":   (0.0747,  0.03, 1.2, "log"),
    "wait_slope":  (2.77,    0.0,  6.0, "linear"),
    "insp_level":  (0.0216,  0.01, 0.6, "log"),
    "end_window":  (18,      1,    30,  "int"),
    "alarm":       (0.00744, 0.0,  3.0, "linear"),
    "max_insp":    (9,       1,    12,  "int"),
}

def policy(assets, system, t, memory, c):
    # minor damage matters less when little time is left to deteriorate
    late = np.minimum(1, system["steps_left"] / c["end_window"])
    minor = late * (c["w1"] * assets["p_state1"] + c["w2"] * assets["p_state2"])
    # a segment just observed in the worst class is one observation from forced replacement
    worst_seen = assets["obs"] - 2 > 1
    risk = minor + assets["p_state3"] + assets["p_state4"] + c["alarm"] * worst_seen
    rel_traffic = assets["traffic"] / system_mean(assets["traffic"])
    value = risk * rel_traffic ** c["traffic_exp"]

    # position of each segment in the order of value (0 = most valuable)
    rank = np.argsort(np.argsort(-value, axis=1), axis=1)
    # repair money still free when this segment's turn comes, in repairs
    slots = system["budget_remaining"] / system_mean(assets["cost_repair"]) - rank

    # each further repair of the period must clear a higher bar while the renewal is far away
    renewal = np.maximum(system["steps_until_renewal"], 1)
    wait_share = (renewal - 1) / renewal
    level = c["threshold"] + c["wait_slope"] * wait_share / np.maximum(slots, 1)

    # request only repairs that can be paid, so that no request blocks the inspections
    repair = (value >= level) & (slots >= 1)

    # inspect only the most valuable doubtful segments that are not repaired now
    inspect = top(value, c["max_insp"], mask=(value >= c["insp_level"]) & (~repair))

    action = np.where(repair, REPAIR, np.where(inspect, INSPECT, NO_ACTION))
    priority = repair + value / (1 + value)
    return action, priority
