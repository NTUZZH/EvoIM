# struct_uc_5, searched in the model estimated from 10000 records (data set 1), search seed 31, 200 calls
PARAMS = {
    # name: (value, low, high, scale)
    "tau_ins":   (0.00166, 1e-05, 0.5,  "log"),
    "tau_rep":   (0.0532,  1e-05, 0.5,  "log"),
    "risk_mult": (8.64,    0.1,   10.0, "linear"),
    "k_ins":     (4,       1,     5,    "int"),
    "t_weight":  (0.0576,  0.0,   1.0,  "linear"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    importance = assets["importance"]
    detected = assets["last_outcome"] == 1

    # Increase inspection threshold linearly over time to reduce early inspection costs
    dynamic_tau = c["tau_ins"] * (1.0 + t * c["t_weight"])

    # Score for inspection: risk-weighted probability
    score = pf * importance * c["risk_mult"]
    is_top_k = top(score, c["k_ins"])

    # Action selection
    action = np.where(pf > dynamic_tau, 1, 0)
    action = np.where(is_top_k, action, 0)
    action = np.where(detected & (pf > c["tau_rep"]), 2, action)

    return action, pf
