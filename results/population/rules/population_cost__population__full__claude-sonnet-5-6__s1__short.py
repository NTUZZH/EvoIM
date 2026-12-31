# cost units, Sonnet, seed 1, short rule c0093, population objective 1.0501, mean normalized cost on the 50 test systems 1.0637
PARAMS = {
    # name: (value, low, high, scale)
    "a_kn":   (364.0, 0.5,   400.0, "log"),
    "a_farm": (1.16,  0.3,   100.0, "log"),
    "k_det":  (3.48,  0.05,  30.0,  "log"),
    "farm":   (0.829, 0.1,   3.0,   "log"),
    "k_ins":  (22.6,  0.005, 100.0, "log"),
    "a_ins":  (1.1,   0.2,   1.3,   "linear"),
    "k_camp": (28.2,  0.001, 100.0, "log"),
}

def policy(assets, system, t, memory, c):
    cr = assets["cost_repair"]
    active = system["steps_left"] > 1
    # thresholds rise when few steps remain to earn back an action
    tail = 1 + 1 / system["steps_left"]
    exposure = assets["cost_failure"] * assets["importance"] * assets["pf"] + np.maximum(assets["risk_wait_6"], 0)

    # family-specific repair test without a detection
    gain = assets["repair_gain_all"]
    margin = c["a_kn"]
    scale = 1
    if system["units"] > 1:
        gain = assets["repair_gain_3"] + assets["risk_next"]
        margin = c["a_farm"]
        scale = c["farm"]

    detected = (assets["last_outcome"] == 1) & (exposure > scale * c["k_det"] * cr * tail)
    repair = active & (detected | (gain > margin * cr))

    # inspection score grows with the time since the component was last looked at or renewed
    since = np.minimum(assets["steps_since_inspection"], assets["steps_since_repair"])
    score = exposure * np.sqrt(1 + since)
    threshold = c["k_ins"] * cr * np.exp(c["a_ins"] * np.log(assets["cost_inspect"] / cr)) * tail
    inspect = active & ~repair & (score > threshold)

    # inspections need a campaign that is paid anyway or that their joint score justifies
    paying = repair & ((assets["level"] + (system["units"] == 1)) > 0)
    worth = np.any(paying, axis=1, keepdims=True) | (system_sum(score * inspect) > c["k_camp"] * system["campaign_price"])

    action = REPAIR * repair + INSPECT * (inspect & worth)
    return action, assets["pf"]
