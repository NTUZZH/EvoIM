# cost units, Haiku, seed 2, best rule c0119, population objective 1.0583, mean normalized cost on the 50 test systems 1.0775
PARAMS = {
    # name: (value, low, high, scale)
    "a": (1.42,    0.05, 20.0, "log"),
    "s": (0.16,    0.0,  3.0,  "linear"),
    "g": (0.00533, 0.0,  1.0,  "linear"),
    "b": (2.92,    0.03, 30.0, "log"),
    "w": (0.464,   0.0,  5.0,  "linear"),
    "u": (0.328,   0.1,  20.0, "log"),
    "v": (4.46,    0.1,  20.0, "log"),
    "m": (61,      1,    100,  "int"),
}

def policy(assets, system, t, memory, c):
    # repair value: blended repair gain minus shared unit risk and repair price
    gain = (1 - c["g"]) * assets["repair_gain_3"] + c["g"] * assets["repair_gain_12"]
    rep_val = gain - c["s"] * assets["shared_risk"] - c["a"] * assets["cost_repair"]
    # inspection value: information value plus near-term risk, minus inspection price
    ins_val = assets["inspection_value_6"] + c["w"] * np.maximum(assets["risk_wait_3"], 0) - c["b"] * assets["cost_inspect"]
    # urgent components: next-step risk large relative to repair price
    urgent = assets["risk_next"] > c["u"] * assets["cost_repair"]
    want_rep = (rep_val > 0) | urgent
    want_ins = (ins_val > 0) & ~want_rep
    cand = want_rep | want_ins
    # score: urgent repairs first, then repairs, then inspections
    score = np.where(want_rep, assets["risk_next"] + rep_val, ins_val)
    chosen = top(score, c["m"], cand)
    # campaign gate on the total value of the chosen set; urgent components bypass it
    total = system_sum(np.where(chosen, np.maximum(score, 0), 0))
    paid = (total > c["v"] * system["campaign_price"]) | urgent
    act_mask = chosen & paid
    action = np.where(act_mask & want_rep, REPAIR, np.where(act_mask & want_ins, INSPECT, NO_ACTION))
    return action, assets["pf"]
