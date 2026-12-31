PARAMS = {
    # name: (value, low, high, scale)
    "rep0":   (1.03e-05, 1e-05, 0.1,    "log"),
    "slope":  (0.00061,  1e-05, 0.3,    "log"),
    "rep1":   (0.194,    0.003, 1.0,    "log"),
    "prev":   (0.119,    0.01,  1.0,    "log"),
    "w0":     (277.0,    0.5,   2000.0, "log"),
    "v0":     (43.2,     0.05,  100.0,  "log"),
    "v1":     (0.829,    0.05,  50.0,   "log"),
    "first":  (12,       1,     16,     "int"),
    "risk_w": (1480.0,   300.0, 3000.0, "log"),
    "camp":   (0.96,     0.1,   15.0,   "log"),
    "spread": (0.338,    0.01,  30.0,   "log"),
    "margin": (1,        0,     8,      "int"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    low = assets["level"] == 0
    high = ~low
    left = system["steps_left"]
    since = assets["steps_since_inspection"]

    # repair after a detection, or blind repair of level 0 (no campaign needed)
    limit = np.where(low, c["rep0"] + c["slope"] * t / system["horizon"], c["rep1"])
    repair = (assets["last_outcome"] == 1) & (pf > limit)
    repair = repair | (low & (pf > c["prev"]) & (left > c["margin"]))

    # information value: exposure of level 0 since the last look, plus one shared round
    value = np.where(low, c["w0"] * pf * since + c["v0"] * (t == c["first"]), c["v1"] * (t == c["first"]))
    net = np.where(left > c["margin"], value, 0) - assets["cost_inspect"]
    net0 = system_sum(net * low)
    net1 = system_sum(net * high)

    # risk charge of the turbine under each inspection set
    after = np.where(repair, 0, assets["pf_next"])
    s0 = 1 - system_sum(after * low)
    s1 = 1 - system_sum(after * high)
    imp0 = system_sum(assets["importance"] * low)
    start = 1 - system_sum((1 - pf) * low) * imp0
    s2 = np.clip(imp0 / system_sum((1 - pf) * high), 0, 1)
    none = 1 - s0 * s1 * s2
    only0 = 1 - s0 * s0 * s0
    with1 = 1 - s1 * s1 * s1
    r_none = c["risk_w"] * np.where(none >= start, none - start, none)
    r0 = c["risk_w"] * np.where(only0 >= start, only0 - start, only0)
    r1 = c["risk_w"] * np.where(with1 >= start, with1 - start, with1)

    # campaign hurdle is higher shortly after the last campaign
    gap = np.maximum(np.min(since, axis=1, keepdims=True), 1)
    free0 = ~np.any(repair & low, axis=1, keepdims=True)
    free1 = ~np.any(repair & high, axis=1, keepdims=True)
    fee = np.where(free1, c["camp"] + c["spread"] * system["campaign_cost"] / (gap * gap), 0)
    g0 = np.where(free0, r_none - r0 + net0 - fee, -1)
    g1 = np.where(free1, r_none - r1 + net1 - fee, -1)
    gb = np.where(free0 & free1, r_none - r1 + net0 + net1 - fee, -1)
    best = np.maximum(np.maximum(g0, g1), np.maximum(gb, 0))
    do0 = (best > 0) & ((g0 == best) | (gb == best))
    do1 = (best > 0) & ((g1 == best) | (gb == best))

    inspect = (low & do0) | (high & do1)
    action = np.where(repair, 2, np.where(inspect, 1, 0))
    return action, pf
