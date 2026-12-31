# cost units, Sonnet, seed 3, short rule c0090, population objective 1.0402, mean normalized cost on the 50 test systems 1.0874
PARAMS = {
    # name: (value, low, high, scale)
    "a":     (3.91,  0.03, 30.0,  "log"),
    "a_top": (0.985, 0.03, 30.0,  "log"),
    "w":     (0.473, 0.01, 10.0,  "log"),
    "b":     (10.2,  0.03, 30.0,  "log"),
    "camp":  (3.42,  0.01, 100.0, "log"),
}

def policy(assets, system, t, memory, c):
    kn = system["units"] == 1
    level = assets["level"]
    # components whose actions count towards the campaign (all but wind level 0)
    main = (level + kn) > 0.5
    g6 = assets["repair_gain_6"]

    # k-out-of-n: simultaneous repairs lower the importance of each other
    rank = np.argsort(np.argsort(-g6, axis=1), axis=1)
    gain = g6 * np.exp(-rank * kn / np.maximum(system["tolerated"], 1))
    # level 1 of a wind turbine has its own hurdle; the turbine's residual risk is charged in wind farms
    hurdle = (c["a"] + (c["a_top"] - c["a"]) * level) * assets["cost_repair"]
    net = gain - hurdle - c["w"] * assets["shared_risk"] * (1 - kn)
    repair = net > 0

    # inspections also get credit for the risk that builds up while waiting
    value = assets["inspection_value_6"] + 0.5 * np.maximum(assets["risk_wait_6"], 0)
    price = c["b"] * assets["cost_inspect"]

    # open the campaign only when the collected net value pays for it
    collected = system_sum(np.maximum(net, 0) * main + np.maximum(value - price, 0) * ~repair)
    size = system["n"] / (system["n"] + 2)
    worth = collected > c["camp"] * size * system["campaign_price"]

    # once the campaign is paid, further inspections have a lower hurdle
    share = 1 - 0.5 * system["campaign_cost"]
    inspect = (value > share * price) & ~repair & worth
    # level-0 repairs of a wind farm need no campaign
    repair = repair & (worth | ~main)

    action = REPAIR * repair + INSPECT * inspect
    return action, assets["pf"]
