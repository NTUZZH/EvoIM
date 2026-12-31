# cost units, Sonnet, seed 1, best rule c0088, population objective 1.0397, mean normalized cost on the 50 test systems 1.0704
PARAMS = {
    # name: (value, low, high, scale)
    "w_fut":  (0.0679, 0.001, 3.0,   "log"),
    "k_det":  (0.829,  0.01,  30.0,  "log"),
    "k_ins":  (3.19,   0.005, 100.0, "log"),
    "a_ins":  (1.12,   0.2,   1.3,   "linear"),
    "e_tol":  (-0.507, -1.5,  1.5,   "linear"),
    "k_camp": (1.94,   0.001, 100.0, "log"),
    "a_wind": (2.14,   0.2,   10.0,  "log"),
    "urg":    (4.07,   0.0,   10.0,  "linear"),
    "b_wind": (1.45,   0.1,   20.0,  "log"),
    "camp_w": (2.11,   0.03,  10.0,  "log"),
    "w_exp":  (0.3,    0.001, 10.0,  "log"),
    "w_det":  (0.5,    0.0,   5.0,   "linear"),
}

def policy(assets, system, t, memory, c):
    cr = assets["cost_repair"]
    ci = assets["cost_inspect"]
    active = system["steps_left"] > 1
    # present failure exposure carried by the component, in money
    present = assets["cost_failure"] * assets["importance"] * assets["pf"]
    if system["units"] == 1:
        # k-out-of-n: repair on a detection with high exposure, inspect on high exposure
        exposure = present + c["w_fut"] * np.maximum(assets["risk_wait_6"], 0)
        repair = active & (assets["last_outcome"] == 1) & (exposure > c["k_det"] * cr)
        threshold = c["k_ins"] * cr * np.exp(c["a_ins"] * np.log(ci / cr) + c["e_tol"] * np.log(system["tolerated"]))
        inspect = active & ~repair & (exposure > threshold)
        # a campaign is opened by a repair or by enough worthwhile inspections together
        worth = np.any(repair, axis=1, keepdims=True) | (system_sum(np.where(inspect, exposure, 0)) > c["k_camp"] * system["campaign_price"])
        action = worth * (REPAIR * repair + INSPECT * inspect)
    else:
        # wind farm: act on the net benefit in money; a fresh detection and present exposure add to it
        found = np.where(assets["last_outcome"] == 1, present, 0)
        net_r = assets["repair_gain_3"] + c["urg"] * assets["risk_next"] + c["w_det"] * found - c["a_wind"] * cr
        net_i = np.maximum(assets["inspection_value_6"] + c["w_exp"] * present - c["b_wind"] * ci, 0)
        repair = active & (net_r > 0)
        inspect = active & ~repair & (net_i > 0)
        # level-0 repairs need no campaign; the rest must pay for it together
        free = repair & (assets["level"] == 0)
        total = system_sum(np.where(repair & ~free, net_r, 0) + np.where(inspect, net_i, 0))
        worth = total > c["camp_w"] * system["campaign_price"]
        action = np.where(worth | free, REPAIR * repair + INSPECT * inspect, NO_ACTION)
    return action, assets["pf"]
