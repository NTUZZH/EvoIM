PARAMS = {
    # name: (value, low, high, scale)
    "renew":  (7.5,    2.0,   1000.0, "log"),
    "worth":  (20.0,   0.1,   500.0,  "log"),
    "info":   (0.061,  0.005, 100.0,  "log"),
    "curv":   (3.65,   0.01,  100.0,  "log"),
    "info1":  (0.46,   0.05,  20.0,   "log"),
    "risk_w": (1630.0, 100.0, 3000.0, "log"),
    "p2_end": (0.0246, 0.005, 0.08,   "log"),
    "camp":   (0.1,    0.001, 100.0,  "log"),
    "bundle": (9.0,    0.001, 30.0,   "log"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    horizon = system["horizon"]
    future = np.maximum(system["steps_left"] - 1, 0)
    p0 = pf[:, 0::2]
    p1 = pf[:, 1::2]
    m0 = assets["pf_next"][:, 0::2]
    n1 = assets["pf_next"][:, 1::2]
    k0 = assets["cost_inspect"][:, 0::2]
    k1 = assets["cost_inspect"][:, 1::2]
    # hidden level 2: known growth, close to cubic in time
    x = t / horizon
    y = (t + 1) / horizon
    s_new = c["p2_end"] * y * y * y
    old = 1 - (1 - p0) * (1 - p1) * (1 - c["p2_end"] * x * x * x)
    # charged risk of each option: level 1 inspected, level 0 inspected, nothing inspected
    x1 = 1 - (1 - n1) * (1 - n1) * (1 - n1)
    q1 = c["risk_w"] * np.where(x1 >= old, x1 - old, x1)
    x0 = 1 - (1 - m0) * (1 - m0) * (1 - m0)
    q0 = c["risk_w"] * np.where(x0 >= old, x0 - old, x0)
    xn = 1 - (1 - m0) * (1 - n1) * (1 - s_new)
    qn = c["risk_w"] * np.where(xn >= old, xn - old, xn)
    # one repair index for level 0: cost of the best option without repair now
    # plus the future burden of carrying the damage over the remaining time
    stay = np.minimum(qn, np.minimum(q0 + k0, q1 + k1))
    rep0 = stay + c["worth"] * p0 * future / horizon > c["renew"]
    xr = 1 - (1 - np.where(rep0, 0, m0)) * (1 - n1) * (1 - s_new)
    qn = c["risk_w"] * np.where(xr >= old, xr - old, xr)
    # inspection gains: avoided charge plus information value
    e0 = np.where(rep0, 0, c["info"] * future * p0 / (1 + c["curv"] * p0) - k0)
    e1 = c["info1"] * c["info"] * future * p1 - k1
    g0 = np.where(rep0, 0, qn - q0 + e0)
    g1 = qn - q1 + e1 + np.maximum(e0, 0)
    ins1 = (g1 > 0) & (g1 >= g0)
    ins0 = ~rep0 & np.where(ins1, e0 > -c["bundle"], g0 > -c["bundle"])
    # one campaign decision for the farm from the summed positive gains
    total = np.sum(np.maximum(np.maximum(g0, g1), 0), axis=1, keepdims=True)
    go = total > c["camp"]
    action = np.zeros(pf.shape)
    action[:, 0::2] = np.where(rep0, REPAIR, np.where(ins0 & go, INSPECT, NO_ACTION))
    action[:, 1::2] = np.where(ins1 & go, INSPECT, NO_ACTION)
    return action, pf
