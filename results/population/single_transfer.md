# Rules found for one system, applied to the other unseen systems

Normalized cost: mean cost of 2,000 episodes of the score stream / reference cost of the system (as per_system.csv). A: rule as found for its own system. B: same structure, constants tuned on the 12 training systems (score.retune, seed 101). The headline leaves out the rule's own system (49 systems). Intervals: 95% bootstrap over systems (10,000 draws, seed 1). Nothing is filled in where a rule fails.

Check 1: Gemma population rule, seed 2: 50 of 50 normalized costs equal per_system.csv in all printed digits, mean 1.11105; largest relative difference from the full-precision score 0.0e+00.
Check 2: the cost of each of the eight rules on its own system equals the stored cost of the individual search exactly.
Check 3: variant A gives a valid action for every component in 375 of 400 pairs of rule and system; 25 pairs fail (see Failures).

## Variant A

| Rule found for | Type | Size | Systems | Mean, without own | Median | Largest | Mean, all 50 | Own system | Same type | Other type | Small | Medium | Large | Gemma population mean, same systems | Sonnet mean, same systems | R-cb+cap, same systems | Against Gemma mean, % (dearer on) | Against R-cb+cap, % (dearer on) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pop_test_struct_uc_00 | k-out-of-n | small | 49 | 1.696 | 1.403 | 8.76 | 1.682 | 0.969 | 1.762 | 1.633 | 1.521 | 1.520 | 2.058 | 1.125 | 1.073 | 1.156 | +50.7 [29.2, 81.7] (38 of 49) | +46.7 [25.4, 77.8] (38 of 49) |
| pop_test_struct_uc_01 | k-out-of-n | small | 24 | 1.207 | 1.145 | 1.70 |  | 1.011 | 1.207 |  | 1.152 | 1.219 | 1.251 | 1.160 | 1.085 | 1.181 | +4.1 [-0.1, 8.7] (14 of 24) | +2.2 [-0.4, 5.9] (13 of 24) |
| pop_test_struct_uc_17 | k-out-of-n | large | 49 | 1.415 | 1.340 | 2.20 | 1.406 | 0.957 | 1.365 | 1.463 | 1.384 | 1.460 | 1.403 | 1.123 | 1.075 | 1.156 | +25.9 [18.5, 33.6] (40 of 49) | +22.4 [15.5, 29.6] (40 of 49) |
| pop_test_struct_uc_18 | k-out-of-n | large | 49 | 2.057 | 1.622 | 17.02 | 2.036 | 1.037 | 2.312 | 1.812 | 2.771 | 1.593 | 1.694 | 1.121 | 1.075 | 1.152 | +83.5 [43.2, 150.8] (43 of 49) | +78.5 [38.9, 144.9] (42 of 49) |
| pop_test_owf_00 | wind farm | small | 49 | 1.358 | 1.190 | 2.86 | 1.350 | 0.977 | 1.281 | 1.431 | 1.295 | 1.270 | 1.512 | 1.127 | 1.077 | 1.159 | +20.5 [11.1, 31.4] (32 of 49) | +17.1 [7.3, 28.5] (32 of 49) |
| pop_test_owf_01 | wind farm | small | 49 | 1.335 | 1.174 | 6.13 | 1.328 | 0.985 | 1.217 | 1.448 | 1.583 | 1.192 | 1.214 | 1.127 | 1.078 | 1.159 | +18.5 [5.9, 39.7] (39 of 49) | +15.2 [2.3, 36.8] (29 of 49) |
| pop_test_owf_17 | wind farm | large | 49 | 2.155 | 1.579 | 16.92 | 2.131 | 0.987 | 1.758 | 2.535 | 2.710 | 1.590 | 2.090 | 1.127 | 1.076 | 1.158 | +91.2 [47.0, 159.6] (43 of 49) | +86.1 [42.7, 153.8] (39 of 49) |
| pop_test_owf_18 | wind farm | large | 49 | 4.060 | 1.778 | 29.07 | 3.999 | 0.998 | 1.332 | 6.678 | 4.463 | 3.999 | 3.641 | 1.128 | 1.074 | 1.151 | +260.0 [151.0, 394.8] (45 of 49) | +252.7 [145.6, 383.3] (44 of 49) |

Not on 49 systems: pop_test_struct_uc_01.

Rules with a value on all 49 systems: 7; mean 2.011, minimum 1.335, maximum 4.060. Number that cost more on their 49 systems than: Gemma 4 12B, population 1 7; Gemma 4 12B, population 2 7; Gemma 4 12B, population 3 7; Sonnet, population 1 7; Sonnet, population 2 7; Sonnet, population 3 7; Gemma 4 12B, population, mean 7; Sonnet, population, mean 7; R-cb+cap 7.

Pooled: per unseen system the mean normalized cost of the single-system rules that were not found on it; relative difference of the means over the systems, %, with interval, and the number of systems on which the single-system rules are dearer.

| Single-system rules | Systems | Rules per system | Mean | Median | Against Gemma population mean | Against Sonnet mean | Against R-cb+cap |
|---|---|---|---|---|---|---|---|
| all rules | 50 unseen | 6 to 8 | 1.924 | 1.596 | +71.0 [50.1, 98.4] (50 of 50) | +78.8 [56.4, 108.2] (50 of 50) | +66.3 [45.7, 93.4] (50 of 50) |
| all rules | k-out-of-n | 7 to 8 | 2.345 | 1.902 | +102.7 [66.3, 150.9] (25 of 25) | +116.0 [75.9, 168.3] (25 of 25) | +99.1 [63.1, 146.9] (25 of 25) |
| all rules | wind farm | 6 to 7 | 1.504 | 1.481 | +37.4 [29.5, 46.8] (25 of 25) | +41.0 [34.0, 49.0] (25 of 25) | +32.3 [24.8, 41.0] (25 of 25) |
| rules found on the same type | 50 unseen | 3 to 4 | 1.526 | 1.321 | +35.6 [22.1, 53.2] (46 of 50) | +41.8 [27.7, 60.1] (49 of 50) | +31.9 [18.4, 49.5] (43 of 50) |
| rules found on the same type | k-out-of-n | 3 to 4 | 1.652 | 1.357 | +42.7 [19.6, 75.7] (22 of 25) | +52.1 [27.0, 87.2] (24 of 25) | +40.2 [16.9, 73.3] (22 of 25) |
| rules found on the same type | wind farm | 3 to 4 | 1.400 | 1.286 | +28.0 [17.9, 40.8] (24 of 25) | +31.3 [22.1, 42.8] (25 of 25) | +23.2 [13.3, 34.8] (21 of 25) |
| rules found on the other type | 50 unseen | 3 to 4 | 2.330 | 1.825 | +107.0 [74.1, 148.6] (50 of 50) | +116.5 [81.3, 160.2] (50 of 50) | +101.3 [69.2, 141.6] (50 of 50) |
| rules found on the other type | k-out-of-n | 4 to 4 | 3.023 | 2.302 | +161.3 [104.2, 233.4] (25 of 25) | +178.4 [117.1, 256.2] (25 of 25) | +156.6 [100.7, 227.1] (25 of 25) |
| rules found on the other type | wind farm | 3 to 3 | 1.636 | 1.604 | +49.5 [41.2, 58.2] (25 of 25) | +53.4 [45.7, 61.2] (25 of 25) | +44.0 [36.1, 52.6] (25 of 25) |

## Variant A, shape corrected

| Rule found for | Type | Size | Systems | Mean, without own | Median | Largest | Mean, all 50 | Own system | Same type | Other type | Small | Medium | Large | Gemma population mean, same systems | Sonnet mean, same systems | R-cb+cap, same systems | Against Gemma mean, % (dearer on) | Against R-cb+cap, % (dearer on) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pop_test_struct_uc_01 | k-out-of-n | small | 49 | 1.182 | 1.123 | 1.70 | 1.178 | 1.011 | 1.207 | 1.157 | 1.144 | 1.203 | 1.201 | 1.126 | 1.076 | 1.158 | +4.9 [1.2, 8.8] (30 of 49) | +2.0 [0.1, 4.3] (26 of 49) |

Rules with a value on all 49 systems: 8; mean 1.907, minimum 1.182, maximum 4.060. Number that cost more on their 49 systems than: Gemma 4 12B, population 1 8; Gemma 4 12B, population 2 8; Gemma 4 12B, population 3 8; Sonnet, population 1 8; Sonnet, population 2 8; Sonnet, population 3 8; Gemma 4 12B, population, mean 8; Sonnet, population, mean 8; R-cb+cap 8.

Pooled: per unseen system the mean normalized cost of the single-system rules that were not found on it; relative difference of the means over the systems, %, with interval, and the number of systems on which the single-system rules are dearer.

| Single-system rules | Systems | Rules per system | Mean | Median | Against Gemma population mean | Against Sonnet mean | Against R-cb+cap |
|---|---|---|---|---|---|---|---|
| all rules | 50 unseen | 7 to 8 | 1.902 | 1.577 | +69.0 [48.0, 96.5] (50 of 50) | +76.8 [54.2, 106.2] (50 of 50) | +64.4 [43.6, 91.7] (50 of 50) |
| all rules | k-out-of-n | 7 to 8 | 2.345 | 1.902 | +102.7 [66.3, 150.9] (25 of 25) | +116.0 [75.9, 168.3] (25 of 25) | +99.1 [63.1, 146.9] (25 of 25) |
| all rules | wind farm | 7 to 8 | 1.459 | 1.453 | +33.4 [26.0, 41.9] (25 of 25) | +36.8 [30.7, 43.9] (25 of 25) | +28.4 [21.7, 36.1] (25 of 25) |

## Variant B

| Rule found for | Type | Size | Systems | Mean, without own | Median | Largest | Mean, all 50 | Own system | Same type | Other type | Small | Medium | Large | Gemma population mean, same systems | Sonnet mean, same systems | R-cb+cap, same systems | Against Gemma mean, % (dearer on) | Against R-cb+cap, % (dearer on) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pop_test_struct_uc_00 | k-out-of-n | small | 49 | 1.214 | 1.113 | 3.62 | 1.213 | 1.137 | 1.270 | 1.161 | 1.176 | 1.159 | 1.310 | 1.125 | 1.073 | 1.156 | +7.9 [1.7, 17.5] (29 of 49) | +5.0 [-1.9, 15.1] (21 of 49) |
| pop_test_struct_uc_17 | k-out-of-n | large | 49 | 1.458 | 1.319 | 6.33 | 1.449 | 1.034 | 1.556 | 1.364 | 1.663 | 1.344 | 1.332 | 1.123 | 1.075 | 1.156 | +29.7 [15.4, 52.3] (40 of 49) | +26.1 [11.3, 48.9] (40 of 49) |
| pop_test_struct_uc_18 | k-out-of-n | large | 49 | 1.225 | 1.109 | 4.07 | 1.227 | 1.339 | 1.293 | 1.159 | 1.367 | 1.160 | 1.123 | 1.121 | 1.075 | 1.152 | +9.3 [1.5, 22.2] (30 of 49) | +6.3 [-2.0, 19.5] (17 of 49) |
| pop_test_owf_00 | wind farm | small | 49 | 1.259 | 1.186 | 2.26 | 1.258 | 1.188 | 1.175 | 1.340 | 1.282 | 1.221 | 1.273 | 1.127 | 1.077 | 1.159 | +11.7 [6.8, 17.4] (38 of 49) | +8.7 [3.5, 14.8] (36 of 49) |
| pop_test_owf_01 | wind farm | small | 49 | 1.221 | 1.117 | 3.88 | 1.217 | 1.031 | 1.155 | 1.283 | 1.373 | 1.156 | 1.123 | 1.127 | 1.078 | 1.159 | +8.3 [0.8, 20.6] (27 of 49) | +5.3 [-2.6, 17.9] (19 of 49) |
| pop_test_owf_17 | wind farm | large | 49 | 1.210 | 1.104 | 3.81 | 1.209 | 1.159 | 1.153 | 1.265 | 1.356 | 1.126 | 1.124 | 1.127 | 1.076 | 1.158 | +7.4 [0.1, 19.3] (30 of 49) | +4.5 [-3.3, 16.8] (21 of 49) |
| pop_test_owf_18 | wind farm | large | 49 | 2.009 | 1.419 | 14.59 | 1.990 | 1.043 | 1.278 | 2.712 | 2.239 | 1.703 | 2.060 | 1.128 | 1.074 | 1.151 | +78.2 [39.5, 136.8] (46 of 49) | +74.6 [36.4, 132.9] (44 of 49) |

Not on 49 systems: pop_test_struct_uc_01.

Rules with a value on all 49 systems: 7; mean 1.371, minimum 1.210, maximum 2.009. Number that cost more on their 49 systems than: Gemma 4 12B, population 1 7; Gemma 4 12B, population 2 7; Gemma 4 12B, population 3 7; Sonnet, population 1 7; Sonnet, population 2 7; Sonnet, population 3 7; Gemma 4 12B, population, mean 7; Sonnet, population, mean 7; R-cb+cap 7.

Pooled: per unseen system the mean normalized cost of the single-system rules that were not found on it; relative difference of the means over the systems, %, with interval, and the number of systems on which the single-system rules are dearer.

| Single-system rules | Systems | Rules per system | Mean | Median | Against Gemma population mean | Against Sonnet mean | Against R-cb+cap |
|---|---|---|---|---|---|---|---|
| all rules | 50 unseen | 6 to 7 | 1.368 | 1.219 | +21.6 [12.4, 36.8] (46 of 50) | +27.2 [16.8, 43.6] (49 of 50) | +18.3 [8.5, 33.9] (43 of 50) |
| all rules | k-out-of-n | 6 to 7 | 1.530 | 1.352 | +32.3 [15.6, 61.2] (24 of 25) | +40.9 [21.9, 72.3] (24 of 25) | +29.9 [13.4, 59.0] (25 of 25) |
| all rules | wind farm | 6 to 7 | 1.206 | 1.176 | +10.3 [7.4, 13.2] (22 of 25) | +13.1 [9.9, 17.2] (25 of 25) | +6.2 [0.6, 12.8] (18 of 25) |
| rules found on the same type | 50 unseen | 2 to 4 | 1.276 | 1.170 | +13.4 [5.9, 24.9] (38 of 50) | +18.6 [10.4, 30.8] (45 of 50) | +10.3 [2.3, 22.2] (35 of 50) |
| rules found on the same type | k-out-of-n | 2 to 3 | 1.363 | 1.220 | +17.8 [3.8, 40.0] (16 of 25) | +25.5 [10.0, 49.0] (21 of 25) | +15.7 [1.6, 38.3] (17 of 25) |
| rules found on the same type | wind farm | 3 to 4 | 1.190 | 1.147 | +8.8 [5.8, 11.8] (22 of 25) | +11.6 [8.6, 15.4] (24 of 25) | +4.8 [-0.7, 11.3] (18 of 25) |
| rules found on the other type | 50 unseen | 3 to 4 | 1.439 | 1.267 | +27.8 [15.9, 47.0] (48 of 50) | +33.7 [20.4, 54.3] (47 of 50) | +24.3 [12.1, 43.6] (43 of 50) |
| rules found on the other type | k-out-of-n | 4 to 4 | 1.650 | 1.456 | +42.6 [20.9, 78.9] (24 of 25) | +51.9 [27.9, 90.6] (24 of 25) | +40.1 [18.8, 75.9] (25 of 25) |
| rules found on the other type | wind farm | 3 to 3 | 1.228 | 1.181 | +12.2 [8.4, 16.4] (24 of 25) | +15.1 [10.5, 20.4] (23 of 25) | +8.1 [1.7, 15.3] (18 of 25) |

## Variant B, shape corrected

| Rule found for | Type | Size | Systems | Mean, without own | Median | Largest | Mean, all 50 | Own system | Same type | Other type | Small | Medium | Large | Gemma population mean, same systems | Sonnet mean, same systems | R-cb+cap, same systems | Against Gemma mean, % (dearer on) | Against R-cb+cap, % (dearer on) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pop_test_struct_uc_01 | k-out-of-n | small | 49 | 1.155 | 1.107 | 1.49 | 1.155 | 1.126 | 1.195 | 1.118 | 1.112 | 1.181 | 1.175 | 1.126 | 1.076 | 1.158 | +2.6 [-0.1, 5.0] (30 of 49) | -0.2 [-2.8, 2.1] (24 of 49) |

Rules with a value on all 49 systems: 8; mean 1.344, minimum 1.155, maximum 2.009. Number that cost more on their 49 systems than: Gemma 4 12B, population 1 8; Gemma 4 12B, population 2 8; Gemma 4 12B, population 3 8; Sonnet, population 1 8; Sonnet, population 2 8; Sonnet, population 3 8; Gemma 4 12B, population, mean 8; Sonnet, population, mean 8; R-cb+cap 7.

Pooled: per unseen system the mean normalized cost of the single-system rules that were not found on it; relative difference of the means over the systems, %, with interval, and the number of systems on which the single-system rules are dearer.

| Single-system rules | Systems | Rules per system | Mean | Median | Against Gemma population mean | Against Sonnet mean | Against R-cb+cap |
|---|---|---|---|---|---|---|---|
| all rules | 50 unseen | 7 to 8 | 1.342 | 1.205 | +19.2 [11.2, 32.6] (46 of 50) | +24.7 [15.4, 39.2] (48 of 50) | +16.0 [7.3, 29.8] (42 of 50) |
| all rules | k-out-of-n | 7 to 8 | 1.489 | 1.330 | +28.7 [14.0, 54.0] (23 of 25) | +37.1 [20.2, 64.7] (23 of 25) | +26.4 [11.9, 51.9] (25 of 25) |
| all rules | wind farm | 7 to 8 | 1.195 | 1.169 | +9.2 [6.7, 11.8] (23 of 25) | +12.1 [9.2, 15.5] (25 of 25) | +5.2 [-0.1, 11.2] (17 of 25) |

## Failures
- pop_test_struct_uc_01, variant A: 25 systems (pop_test_owf_00, pop_test_owf_01, pop_test_owf_02, pop_test_owf_03, pop_test_owf_04, pop_test_owf_05, pop_test_owf_06, pop_test_owf_07, pop_test_owf_08, pop_test_owf_09, pop_test_owf_10, pop_test_owf_11, pop_test_owf_12, pop_test_owf_13, pop_test_owf_14, pop_test_owf_15, pop_test_owf_16, pop_test_owf_17, pop_test_owf_18, pop_test_owf_19, pop_test_owf_20, pop_test_owf_21, pop_test_owf_22, pop_test_owf_23, pop_test_owf_24); pop_test_owf_00: runtime: runtime error in `worth = np.where(system["campaign_price"] > 0,`: operands could not be broadcast together with shapes () (2000,1) (3,1); assets have shape (episodes, components), sums over components (episodes, 1)
- pop_test_struct_uc_01, variant B: 6 systems (pop_train_owf_00, pop_train_owf_01, pop_train_owf_02, pop_train_owf_03, pop_train_owf_04, pop_train_owf_05); pop_train_owf_00: runtime: runtime error in `worth = np.where(system["campaign_price"] > 0,`: operands could not be broadcast together with shapes () (200,1) (2,1); assets have shape (episodes, components), sums over components (episodes, 1)

## Constants of variant B

| Rule | Objective on the training systems before and after (search episodes 200 to 2,199) | Constants |
|---|---|---|
| pop_test_struct_uc_00 | 1.5143, 1.1520 | num1 1, num2 4.93, repair_threshold 2.36, inspect_threshold 0.792, risk_weight 3.15, tau_ins 0.163, share 0.913, min_pf_repair 0.00101, h_idx_1 21, h_idx_2 28, h_idx_3 6 |
| pop_test_struct_uc_01, shape corrected | 1.2731, 1.1377 | num1 1, num2 1, repair_mult 2.57, inspect_mult 1.39, campaign_mult 1.05, look_ahead 1 |
| pop_test_struct_uc_17 | 1.6373, 1.2939 | num1 0.553, risk_weight_next 0.938, risk_weight_wait 0.457, pf_penalty 0.564, rep_cost_mult 0.988, ins_cost_mult 4.6, rep_threshold 0.0353, ins_threshold 0.00169, camp_thresh 0.327, urgent_mult 1.83 |
| pop_test_struct_uc_18 | 2.9900, 1.1745 | tau_ins 0.329, tau_rep 688.0, tau_det 0.157, e_rep 0, e_ins 6, share 0.948, period 1, rep_gain_thresh 12.0, risk_weight 9.72 |
| pop_test_owf_00 | 1.3397, 1.2194 | num1 6, num2 18, h_idx 14, rep_thresh 1.93, ins_thresh 0.00182, risk_min 0.00173 |
| pop_test_owf_01 | 1.2663, 1.1708 | tau_ins 0.402, tau_rep 1000.0, tau_det 0.164, e_rep 0, e_ins 5 |
| pop_test_owf_17 | 4.5489, 1.1454 | tau_ins 0.444, tau_rep 258.0, tau_det 0.185, e_ins 5, tau_risk_next 0.375 |
| pop_test_owf_18 | 4.5932, 1.6566 | repair_gain_threshold 95.5, inspect_gain_threshold 33.4, risk_wait_weight 3.6, level_0_repair_bias 9.57, level_1_repair_bias 5.17, min_pf_for_inspect 0.00127 |
