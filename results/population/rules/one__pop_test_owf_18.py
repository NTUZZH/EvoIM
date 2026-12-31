# searched for pop_test_owf_18 alone, 400 calls, Gemma
PARAMS = {
    # name: (value, low, high, scale)
    "repair_gain_threshold":  (40.7,    0.0, 100.0, "linear"),
    "inspect_gain_threshold": (58.1,    0.0, 100.0, "linear"),
    "risk_wait_weight":       (4.43,    0.0, 5.0,   "linear"),
    "level_0_repair_bias":    (9.94,    0.0, 10.0,  "linear"),
    "level_1_repair_bias":    (4.37,    0.0, 10.0,  "linear"),
    "min_pf_for_inspect":     (0.00125, 0.0, 0.1,   "linear"),
}

def policy(assets, system, t, memory, c):
    # Repair logic: Focus on components where repair_gain_all covers cost and exceeds a threshold.
    # We add a bias based on the level to encourage repairs on critical level 0 components.
    repair_gain = assets["repair_gain_all"]
    repair_cost = assets["cost_repair"]

    # Level-specific bias: level 0 is often more critical but cheaper to fix.
    bias = np.where(assets["level"] == 0, c["level_0_repair_bias"], c["level_1_repair_bias"])

    repair_mask = (repair_gain > repair_cost) & (repair_gain > c["repair_gain_threshold"]) & (repair_gain > bias)

    # Inspection logic:
    # Inspect if repair is not happening, and inspection_value is high relative to cost.
    # Also consider risk_wait_all to catch components that are deteriorating fast.
    inspect_gain = assets["inspection_value_all"]
    inspect_cost = assets["cost_inspect"]

    # Use risk_wait_all as a secondary trigger for inspection if the gain is borderline
    risk_trigger = assets["risk_wait_all"] > (c["risk_wait_weight"] * inspect_cost)

    inspect_mask = (~repair_mask) & (
        ((inspect_gain > inspect_cost) & (inspect_gain > c["inspect_gain_threshold"])) |
        (risk_trigger & (assets["pf"] > c["min_pf_for_inspect"]))
    )

    action = np.zeros_like(assets["pf"])
    action[repair_mask] = 2
    action[inspect_mask] = 1

    # Priority is pf, but we can weight it by importance to ensure critical components are handled first
    priority = assets["pf"] * assets["importance"]

    return action, priority
