PARAMS = {
    # name: (value, low, high, scale)
    "tau_ins": (0.00192, 0.0002, 0.05,  "log"),
    "w_ins":   (0.0512,  0.01,   100.0, "log"),
    "gap":     (0,       0,      6,     "int"),
    "count":   (8,       1,      10,    "int"),
    "tau_rep": (0.0322,  0.01,   0.9,   "log"),
    "w_rep":   (0.0155,  0.01,   50.0,  "log"),
    "late":    (0.0545,  0.01,   30.0,  "log"),
    "stop":    (6,       0,      12,    "int"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    importance = assets["importance"]
    detected = assets["last_outcome"] == 1
    # a component matters more when the rest of the system has little reserve left
    urgency = assets["pf_next"] * (1 + c["w_ins"] * importance)
    due = assets["steps_since_inspection"] >= c["gap"]
    wanted = due & (urgency > c["tau_ins"])
    # routine inspections go to the most urgent components and stop near the end
    routine = wanted & top(urgency, c["count"], wanted)
    if system["steps_left"] <= c["stop"]:
        routine = np.zeros(pf.shape) > 0
    # a detection is followed up at once, unless it is already irrelevant
    follow_up = detected & (urgency > c["tau_ins"])
    action = np.where(routine | follow_up, INSPECT, NO_ACTION)
    # one doubtful component is tolerated longer than one in an already weakened system
    threshold = c["tau_rep"] * (1 + c["late"] / system["steps_left"]) / (1 + c["w_rep"] * importance)
    action = np.where(pf > threshold, REPAIR, action)
    return action, pf
