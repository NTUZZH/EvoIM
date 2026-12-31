# struct_uc_5, searched in the model estimated from 1000 records (data set 1), search seed 32, 200 calls
PARAMS = {
    # name: (value, low, high, scale)
    "num1":        (0.0139,  0.01,  1.0, "log"),
    "tau_ins":     (6.5e-05, 1e-06, 0.1, "log"),
    "tau_rep":     (0.0474,  1e-06, 0.5, "log"),
    "ins_penalty": (0.409,   0.1,   2.0, "linear"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    detected = assets["last_outcome"] == 1
    importance = assets["importance"]
    steps_left = system["steps_left"]

    # Count detections/inspections to avoid redundant inspections in the same step
    # Note: The problem states outcomes are seen at the next step, so we check last_outcome
    num_detections = np.sum(assets["last_outcome"] == 1, axis=1, keepdims=True)

    # Adjust threshold: higher pf required for inspection if many detections occur
    threshold = c["tau_ins"] / (importance * (steps_left / system["horizon"]) + c["num1"])
    threshold = threshold * (1.0 + c["ins_penalty"] * num_detections)

    action = np.where(pf > threshold, 1, 0)
    action = np.where(detected & (pf > c["tau_rep"]), 2, action)

    return action, pf
