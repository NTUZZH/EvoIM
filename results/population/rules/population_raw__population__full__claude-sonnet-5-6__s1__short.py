# raw fields, Sonnet, seed 1, short rule c0080, population objective 1.0432, mean normalized cost on the 50 test systems 1.0786
PARAMS = {
    # name: (value, low, high, scale)
    "floor":     (0.00065, 0.0002, 1.0,  "log"),
    "size_pow":  (0.757,   -0.5,   1.5,  "linear"),
    "look":      (6.55,    0.01,   30.0, "log"),
    "failed_w":  (0.096,   0.001,  3.0,  "log"),
    "rep_ratio": (1.7,     0.02,   10.0, "log"),
    "ins_ratio": (2.45,    0.05,   20.0, "log"),
    "load_w":    (7.0,     0.01,   16.0, "log"),
    "dmg_w":     (1.85,    0.01,   30.0, "log"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    tol = system["tolerated"]
    left = system["steps_left"]

    # redundant systems only: the weight has a floor that grows with the size and the used redundancy
    load = system_sum(pf) / (1 + tol)
    floor = np.minimum(1, c["floor"] * np.exp(c["size_pow"] * np.log(system["n"] / (1 + tol)) + c["load_w"] * load))
    weight = np.maximum(assets["importance"], floor * np.minimum(tol, 1))

    stake = assets["cost_failure"] * weight
    growth = np.maximum(assets["pf_next"] - pf, 0)
    ahead = stake * growth * np.minimum(left, c["look"]) * (1 + c["dmg_w"] * assets["cond_mean"])

    # wind farm, level 0: a repair needs no campaign and is compared with its price alone
    paid = (assets["level"] > 0) | (tol > 0)
    gain = ahead + c["failed_w"] * stake * pf * np.minimum(left - 1, 1)
    repair = gain > (1 + (c["rep_ratio"] - 1) * paid) * assets["cost_repair"]

    price = c["ins_ratio"] * assets["cost_inspect"]
    value = ahead + 0.5 * stake * pf
    want = (value > price) & ~repair & (left > 1)

    # a campaign is opened by a paid repair or by enough total surplus of the wanted inspections
    surplus = system_sum((value - price) * want)
    opened = (surplus > 2 * c["ins_ratio"] * system["campaign_price"]) | np.any(repair & paid, axis=1, keepdims=True)
    inspect = want & opened

    action = REPAIR * repair + INSPECT * inspect
    return action, pf
