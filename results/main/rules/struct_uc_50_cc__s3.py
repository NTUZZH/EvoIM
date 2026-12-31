PARAMS = {
    # name: (value, low, high, scale)
    "tau_rep": (0.0662,   0.01,   0.9, "log"),
    "tau_ins": (0.000445, 0.0001, 0.1, "log"),
    "t_limit": (26,       0,      30,  "int"),
}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    importance = assets["importance"]
    detected = assets["last_outcome"] == 1

    # Combined repair condition: detected and significant pf,
    # or very high importance-weighted pf.
    rep_cond = (detected & (pf > c["tau_rep"])) | \
                ((pf * importance > c["tau_rep"]) & (importance > 0.5))

    # Inspection logic: inspect if pf is significant and not being repaired.
    ins_mask = (pf > c["tau_ins"]) & (t < c["t_limit"]) & (~rep_cond)

    # Initialize actions
    action = np.zeros_like(pf)

    # Apply inspection
    action = np.where(ins_mask, 1, action)

    # Apply repair (overwrites inspection if both triggered)
    action = np.where(rep_cond, 2, action)

    return action, pf
