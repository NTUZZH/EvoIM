PARAMS = {
    # name: (value, low, high, scale)
    "gain":      (47700.0,  100.0, 100000.0, "log"),
    "tau_ins":   (0.00104,  1e-06, 0.1,      "log"),
    "tau_det":   (1.34e-05, 1e-06, 0.5,      "log"),
    "m_ins":     (9,        1,     10,       "int"),
    "m_rep":     (10,       1,     10,       "int"),
    "late":      (5,        0,     30,       "int"),
    "sys_floor": (2.06e-05, 1e-06, 0.1,      "log"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    imp = assets["importance"]
    detected = assets["last_outcome"] == 1
    # expected risk reduction if this component is repaired, in cost units
    value = imp * pf * c["gain"]
    worth = value > assets["cost_repair"]
    risky = system["pf_sys"] > c["sys_floor"]
    closing = np.full(pf.shape, system["steps_left"] > c["late"])
    # repair: detected, worth it, system at risk; capped per step by top
    rep_mask = detected & worth & risky
    rep = top(value, c["m_rep"], rep_mask)
    # inspect: undetected components above threshold while the horizon is open,
    # plus detected components not repaired whose pf is still notable
    ins_open = closing & (pf > c["tau_ins"]) & ~detected
    ins_det = detected & (pf > c["tau_det"])
    ins_mask = (ins_open | ins_det) & ~rep
    ins = top(pf, c["m_ins"], ins_mask)
    action = np.where(rep, REPAIR, np.where(ins, INSPECT, NO_ACTION))
    return action, pf
