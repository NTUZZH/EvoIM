| Arm | Seed | Rule | Objective (training) | Normalized cost, 50 test systems | Below R-money, % | Below R-cb, % | Wins against R-money, R-cb | K | Lines | Constants |
|---|---|---|---|---|---|---|---|---|---|---|
| R-raw |  | population constants | 0.0000 | 2.3284 [1.890, 2.837] | -92.4 [-133.5, -58.1] | -99.5 [-141.7, -62.5] | 10, 5 |  |  |  |
| R-money |  | population constants | 0.0000 | 1.2100 [1.127, 1.339] | 0.0 [0.0, 0.0] | -3.7 [-15.8, 4.0] | 0, 32 |  |  |  |
| R-cb |  | population constants | 0.0000 | 1.1669 [1.133, 1.203] | 3.6 [-4.2, 13.6] | 0.0 [0.0, 0.0] | 18, 0 |  |  |  |
| R-cb+risk |  | population constants | 0.0000 | 1.1732 [1.139, 1.211] | 3.0 [-4.3, 12.9] | -0.5 [-2.8, 1.4] | 19, 18 |  |  |  |
| R-cb+cap |  | population constants | 0.0000 | 1.1572 [1.125, 1.192] | 4.4 [-3.3, 14.3] | 0.8 [-0.1, 2.0] | 20, 22 |  |  |  |
| no prices, Haiku | 1 | best | 1.1804 | 1.2913 [1.209, 1.402] | -6.7 [-13.1, -1.1] | -10.7 [-21.1, -3.2] | 9, 15 | 11 | 11 | 7 |
| no prices, Haiku | 2 | best | 1.1882 | 1.3882 [1.268, 1.531] | -14.7 [-24.3, -6.9] | -19.0 [-31.3, -8.9] | 10, 20 | 27 | 26 | 12 |
| no prices, Haiku | 3 | best | 1.2073 | 1.2573 [1.180, 1.356] | -3.9 [-10.5, 1.8] | -7.7 [-16.9, -0.8] | 17, 22 | 19 | 21 | 9 |
| cost units, Haiku | 1 | best | 1.0583 | 1.1097 [1.060, 1.183] | 8.3 [5.0, 12.1] | 4.9 [-2.2, 9.9] | 41, 40 | 19 | 19 | 10 |
| cost units, Haiku | 2 | best | 1.0583 | 1.0775 [1.057, 1.101] | 10.9 [4.7, 19.5] | 7.7 [4.8, 10.4] | 37, 40 | 17 | 15 | 8 |
| cost units, Haiku | 3 | best | 1.0616 | 1.0955 [1.074, 1.120] | 9.5 [3.0, 18.2] | 6.1 [3.3, 8.8] | 31, 35 | 13 | 14 | 7 |
| cost units, Gemma 4 12B | 1 | best | 1.0986 | 1.1458 [1.111, 1.185] | 5.3 [-2.1, 15.0] | 1.8 [-1.3, 4.8] | 30, 26 | 19 | 24 | 8 |
| cost units, Gemma 4 12B | 2 | best | 1.0804 | 1.1111 [1.082, 1.144] | 8.2 [1.4, 17.3] | 4.8 [1.9, 7.6] | 31, 34 | 18 | 25 | 8 |
| cost units, Gemma 4 12B | 3 | best | 1.0643 | 1.1200 [1.089, 1.156] | 7.4 [0.6, 16.6] | 4.0 [0.8, 7.0] | 31, 29 | 18 | 24 | 8 |
| cost units, EvoIM-12B | 1 | best | 1.1257 | 1.1669 [1.133, 1.203] | 3.6 [-4.2, 13.6] | 0.0 [-0.0, 0.0] | 18, 5 | 18 | 21 | 5 |
| cost units, EvoIM-12B | 2 | best | 1.0954 | 1.1452 [1.114, 1.179] | 5.4 [-2.0, 15.0] | 1.9 [0.5, 3.5] | 21, 27 | 19 | 21 | 6 |
| cost units, EvoIM-12B | 3 | best | 1.1143 | 1.1487 [1.117, 1.183] | 5.1 [-2.8, 15.0] | 1.6 [-1.2, 4.4] | 22, 26 | 26 | 26 | 8 |
| cost units, Sonnet | 1 | best | 1.0397 | 1.0704 [1.051, 1.092] | 11.5 [5.1, 20.1] | 8.3 [5.3, 11.3] | 41, 37 | 26 | 25 | 12 |
| cost units, Sonnet | 1 | short | 1.0501 | 1.0637 [1.044, 1.085] | 12.1 [5.7, 20.8] | 8.8 [6.7, 11.1] | 44, 46 | 14 | 23 | 7 |
| cost units, Sonnet | 1 | pruned | 1.0415 | 1.0728 [1.052, 1.096] | 11.3 [4.8, 20.0] | 8.1 [4.9, 11.2] | 40, 38 | 19 | 22 | 9 |
| cost units, Sonnet | 2 | best | 1.0608 | 1.0703 [1.050, 1.092] | 11.5 [5.2, 20.2] | 8.3 [5.7, 10.8] | 41, 40 | 22 | 20 | 11 |
| cost units, Sonnet | 2 | short | 1.0660 | 1.1159 [1.057, 1.214] | 7.8 [5.6, 10.0] | 4.4 [-5.3, 10.4] | 47, 42 | 10 | 14 | 6 |
| cost units, Sonnet | 2 | pruned | 1.0627 | 1.0705 [1.053, 1.090] | 11.5 [5.1, 20.1] | 8.3 [5.7, 10.8] | 41, 41 | 15 | 18 | 7 |
| cost units, Sonnet | 3 | best | 1.0402 | 1.0874 [1.063, 1.115] | 10.1 [3.4, 19.0] | 6.8 [3.8, 9.7] | 36, 34 | 12 | 19 | 5 |
| cost units, Sonnet | 3 | short | 1.0402 | 1.0874 [1.063, 1.115] | 10.1 [3.4, 19.0] | 6.8 [3.8, 9.7] | 36, 34 | 12 | 19 | 5 |
| cost units, Sonnet | 3 | pruned | 1.0396 | 1.0898 [1.064, 1.119] | 9.9 [3.1, 18.8] | 6.6 [3.5, 9.6] | 36, 34 | 10 | 18 | 4 |
| genetic programming | 1 | best | 1.1151 | 1.1440 [1.113, 1.178] | 5.5 [-2.1, 15.2] | 2.0 [0.4, 4.0] | 24, 26 | 11 | 19 | 7 |
| genetic programming, full grammar | 1 | best | 1.0655 | 1.1360 [1.104, 1.171] | 6.1 [-0.5, 15.4] | 2.6 [-0.7, 5.8] | 26, 31 | 16 | 22 | 11 |
| genetic programming, full grammar | 1 | pruned | 1.0660 | 1.1347 [1.103, 1.170] | 6.2 [-0.4, 15.5] | 2.8 [-0.6, 5.9] | 26, 32 | 10 | 18 | 5 |
| genetic programming, full grammar | 2 | best | 1.0566 | 1.1002 [1.075, 1.127] | 9.1 [2.7, 17.9] | 5.7 [2.9, 8.4] | 35, 33 | 11 | 18 | 7 |
| genetic programming, full grammar | 2 | pruned | 1.0539 | 1.1018 [1.075, 1.131] | 8.9 [2.5, 17.8] | 5.6 [2.6, 8.4] | 34, 35 | 7 | 14 | 3 |
| genetic programming, full grammar | 3 | best | 1.0557 | 1.0942 [1.068, 1.123] | 9.6 [3.0, 18.5] | 6.2 [3.6, 8.9] | 35, 36 | 9 | 16 | 5 |
| genetic programming, full grammar | 3 | pruned | 1.0549 | 1.0956 [1.069, 1.125] | 9.5 [2.8, 18.4] | 6.1 [3.5, 8.8] | 34, 35 | 7 | 14 | 3 |
| raw fields, Sonnet | 1 | best | 1.0354 | 1.0927 [1.065, 1.124] | 9.7 [2.7, 18.7] | 6.4 [3.0, 9.7] | 37, 34 | 22 | 27 | 11 |
| raw fields, Sonnet | 1 | short | 1.0432 | 1.0786 [1.058, 1.101] | 10.9 [4.2, 19.6] | 7.6 [4.5, 10.6] | 40, 36 | 12 | 22 | 8 |
| raw fields, Sonnet | 2 | best | 1.0365 | 1.0859 [1.050, 1.143] | 10.3 [1.7, 19.6] | 6.9 [1.6, 11.0] | 41, 41 | 15 | 15 | 8 |
| raw fields, Sonnet | 2 | short | 1.0453 | 1.0936 [1.065, 1.133] | 9.6 [2.2, 18.7] | 6.3 [2.4, 9.6] | 35, 38 | 8 | 12 | 4 |
| raw fields, Sonnet | 3 | best | 1.0357 | 1.0801 [1.057, 1.111] | 10.7 [3.7, 19.6] | 7.4 [3.8, 10.8] | 39, 36 | 27 | 34 | 12 |
| raw fields, Sonnet | 3 | short | 1.0409 | 1.1476 [1.071, 1.273] | 5.2 [1.2, 9.1] | 1.7 [-10.4, 9.5] | 38, 34 | 14 | 24 | 8 |

Mean normalized cost by family and size
| Arm | Seed | Rule | k-out-of-n | k-out-of-n small | k-out-of-n medium | k-out-of-n large | wind farm | wind farm small | wind farm medium | wind farm large |
|---|---|---|---|---|---|---|---|---|---|---|
| R-raw |  | population constants | 3.084 | 2.548 | 2.937 | 3.835 | 1.573 | 1.490 | 1.773 | 1.465 |
| R-money |  | population constants | 1.270 | 1.529 | 1.151 | 1.096 | 1.150 | 1.167 | 1.137 | 1.146 |
| R-cb |  | population constants | 1.175 | 1.128 | 1.189 | 1.214 | 1.159 | 1.151 | 1.173 | 1.154 |
| R-cb+risk |  | population constants | 1.185 | 1.130 | 1.171 | 1.261 | 1.161 | 1.206 | 1.117 | 1.156 |
| R-cb+cap |  | population constants | 1.178 | 1.133 | 1.190 | 1.217 | 1.136 | 1.125 | 1.149 | 1.136 |
| no prices, Haiku | 1 | best | 1.273 | 1.452 | 1.169 | 1.177 | 1.309 | 1.162 | 1.290 | 1.493 |
| no prices, Haiku | 2 | best | 1.455 | 1.583 | 1.217 | 1.548 | 1.322 | 1.217 | 1.242 | 1.519 |
| no prices, Haiku | 3 | best | 1.305 | 1.381 | 1.237 | 1.286 | 1.210 | 1.098 | 1.203 | 1.343 |
| cost units, Haiku | 1 | best | 1.158 | 1.257 | 1.110 | 1.094 | 1.062 | 1.078 | 1.065 | 1.039 |
| cost units, Haiku | 2 | best | 1.092 | 1.096 | 1.070 | 1.111 | 1.063 | 1.101 | 1.052 | 1.031 |
| cost units, Haiku | 3 | best | 1.090 | 1.098 | 1.078 | 1.093 | 1.101 | 1.125 | 1.090 | 1.085 |
| cost units, Gemma 4 12B | 1 | best | 1.188 | 1.127 | 1.170 | 1.273 | 1.104 | 1.181 | 1.079 | 1.042 |
| cost units, Gemma 4 12B | 2 | best | 1.145 | 1.116 | 1.104 | 1.219 | 1.077 | 1.124 | 1.061 | 1.039 |
| cost units, Gemma 4 12B | 3 | best | 1.138 | 1.142 | 1.087 | 1.185 | 1.102 | 1.128 | 1.122 | 1.052 |
| cost units, EvoIM-12B | 1 | best | 1.175 | 1.128 | 1.189 | 1.214 | 1.159 | 1.151 | 1.173 | 1.154 |
| cost units, EvoIM-12B | 2 | best | 1.169 | 1.125 | 1.173 | 1.213 | 1.122 | 1.117 | 1.101 | 1.148 |
| cost units, EvoIM-12B | 3 | best | 1.174 | 1.125 | 1.170 | 1.233 | 1.123 | 1.100 | 1.151 | 1.122 |
| cost units, Sonnet | 1 | best | 1.102 | 1.124 | 1.093 | 1.086 | 1.039 | 1.050 | 1.037 | 1.027 |
| cost units, Sonnet | 1 | short | 1.083 | 1.066 | 1.079 | 1.107 | 1.044 | 1.051 | 1.053 | 1.028 |
| cost units, Sonnet | 1 | pruned | 1.106 | 1.130 | 1.106 | 1.079 | 1.040 | 1.051 | 1.038 | 1.028 |
| cost units, Sonnet | 2 | best | 1.078 | 1.088 | 1.082 | 1.063 | 1.063 | 1.040 | 1.106 | 1.046 |
| cost units, Sonnet | 2 | short | 1.172 | 1.344 | 1.069 | 1.081 | 1.060 | 1.065 | 1.077 | 1.036 |
| cost units, Sonnet | 2 | pruned | 1.076 | 1.086 | 1.067 | 1.074 | 1.065 | 1.046 | 1.106 | 1.045 |
| cost units, Sonnet | 3 | best | 1.077 | 1.080 | 1.056 | 1.095 | 1.097 | 1.119 | 1.060 | 1.111 |
| cost units, Sonnet | 3 | short | 1.077 | 1.080 | 1.056 | 1.095 | 1.097 | 1.119 | 1.060 | 1.111 |
| cost units, Sonnet | 3 | pruned | 1.082 | 1.081 | 1.056 | 1.108 | 1.098 | 1.121 | 1.060 | 1.110 |
| genetic programming | 1 | best | 1.176 | 1.133 | 1.185 | 1.216 | 1.112 | 1.101 | 1.152 | 1.083 |
| genetic programming, full grammar | 1 | best | 1.129 | 1.143 | 1.117 | 1.124 | 1.143 | 1.090 | 1.166 | 1.182 |
| genetic programming, full grammar | 1 | pruned | 1.126 | 1.135 | 1.118 | 1.125 | 1.143 | 1.088 | 1.167 | 1.181 |
| genetic programming, full grammar | 2 | best | 1.136 | 1.147 | 1.160 | 1.100 | 1.064 | 1.063 | 1.061 | 1.069 |
| genetic programming, full grammar | 2 | pruned | 1.137 | 1.157 | 1.155 | 1.097 | 1.066 | 1.063 | 1.056 | 1.081 |
| genetic programming, full grammar | 3 | best | 1.128 | 1.115 | 1.154 | 1.117 | 1.060 | 1.060 | 1.060 | 1.059 |
| genetic programming, full grammar | 3 | pruned | 1.127 | 1.114 | 1.154 | 1.115 | 1.064 | 1.059 | 1.060 | 1.073 |
| raw fields, Sonnet | 1 | best | 1.141 | 1.142 | 1.121 | 1.161 | 1.044 | 1.035 | 1.057 | 1.041 |
| raw fields, Sonnet | 1 | short | 1.102 | 1.096 | 1.096 | 1.113 | 1.056 | 1.050 | 1.070 | 1.048 |
| raw fields, Sonnet | 2 | best | 1.107 | 1.183 | 1.055 | 1.074 | 1.065 | 1.051 | 1.069 | 1.075 |
| raw fields, Sonnet | 2 | short | 1.115 | 1.147 | 1.087 | 1.107 | 1.072 | 1.071 | 1.088 | 1.058 |
| raw fields, Sonnet | 3 | best | 1.107 | 1.144 | 1.063 | 1.111 | 1.053 | 1.046 | 1.069 | 1.044 |
| raw fields, Sonnet | 3 | short | 1.232 | 1.476 | 1.059 | 1.131 | 1.063 | 1.056 | 1.083 | 1.051 |

Paired: mean over the systems of 1 - cost / reference, %; transfer loss, %
| Arm | Seed | Rule | vs R-money | vs R-cb | vs R-raw | transfer loss |
|---|---|---|---|---|---|---|
| R-raw |  | population constants | -96.4 [-139.1, -60.4] | -98.2 [-139.5, -62.1] | 0.0 [0.0, 0.0] | 125.9 (median 53.1) |
| R-money |  | population constants | 0.0 [0.0, 0.0] | -5.2 [-18.7, 3.4] | 48.0 [36.8, 57.2] | 16.2 (median 6.3) |
| R-cb |  | population constants | -0.7 [-4.8, 4.0] | 0.0 [0.0, 0.0] | 49.9 [38.5, 58.6] | 11.9 (median 8.1) |
| R-cb+risk |  | population constants | -1.0 [-5.1, 3.5] | -0.7 [-2.9, 1.1] | 49.6 [38.1, 58.5] | 13.0 (median 9.1) |
| R-cb+cap |  | population constants | 0.2 [-3.9, 4.8] | 0.7 [-0.2, 1.8] | 50.3 [39.1, 58.9] | 11.4 (median 8.5) |
| no prices, Haiku | 1 | best | -8.6 [-14.4, -3.7] | -11.9 [-23.5, -3.8] | 44.5 [32.2, 54.2] |  |
| no prices, Haiku | 2 | best | -16.4 [-25.9, -8.6] | -19.6 [-32.8, -9.3] | 40.4 [27.5, 50.3] |  |
| no prices, Haiku | 3 | best | -6.0 [-12.0, -1.1] | -8.7 [-18.5, -1.4] | 46.0 [34.2, 55.2] |  |
| cost units, Haiku | 1 | best | 6.5 [4.5, 8.8] | 3.8 [-4.2, 9.1] | 52.3 [42.3, 60.3] |  |
| cost units, Haiku | 2 | best | 7.2 [4.0, 11.1] | 6.9 [4.2, 9.5] | 53.7 [42.9, 62.0] |  |
| cost units, Haiku | 3 | best | 5.6 [2.2, 9.6] | 5.4 [2.8, 7.9] | 52.9 [41.8, 61.5] |  |
| cost units, Gemma 4 12B | 1 | best | 1.3 [-2.9, 6.0] | 1.3 [-1.6, 4.1] | 50.8 [39.8, 59.3] |  |
| cost units, Gemma 4 12B | 2 | best | 4.3 [0.7, 8.6] | 4.2 [1.5, 6.8] | 52.3 [41.6, 60.4] |  |
| cost units, Gemma 4 12B | 3 | best | 3.6 [-0.0, 7.9] | 3.4 [0.4, 6.3] | 51.9 [40.9, 60.4] |  |
| cost units, EvoIM-12B | 1 | best | -0.7 [-4.8, 4.0] | 0.0 [-0.0, 0.0] | 49.9 [38.5, 58.6] |  |
| cost units, EvoIM-12B | 2 | best | 1.3 [-2.5, 5.7] | 1.7 [0.3, 3.2] | 50.8 [39.6, 59.4] |  |
| cost units, EvoIM-12B | 3 | best | 0.7 [-3.7, 5.5] | 1.0 [-1.6, 3.7] | 50.7 [39.7, 59.1] |  |
| cost units, Sonnet | 1 | best | 7.7 [4.5, 11.7] | 7.4 [4.5, 10.3] | 54.0 [43.2, 62.3] | 5.4 (median 3.2) |
| cost units, Sonnet | 1 | short | 8.3 [5.2, 12.2] | 8.2 [6.2, 10.3] | 54.3 [44.1, 62.2] |  |
| cost units, Sonnet | 1 | pruned | 7.5 [4.2, 11.5] | 7.1 [4.3, 10.1] | 53.9 [43.1, 62.2] |  |
| cost units, Sonnet | 2 | best | 7.8 [4.7, 11.7] | 7.6 [5.1, 10.0] | 54.0 [43.4, 62.3] | 5.4 (median 3.1) |
| cost units, Sonnet | 2 | short | 6.7 [5.0, 8.7] | 2.9 [-7.8, 9.6] | 52.1 [42.0, 60.2] |  |
| cost units, Sonnet | 2 | pruned | 7.7 [4.6, 11.6] | 7.5 [5.0, 10.0] | 54.0 [43.4, 62.3] |  |
| cost units, Sonnet | 3 | best | 6.2 [2.7, 10.4] | 6.0 [3.1, 8.9] | 53.3 [42.2, 61.9] | 9.3 (median 6.5) |
| cost units, Sonnet | 3 | short | 6.2 [2.7, 10.4] | 6.0 [3.1, 8.9] | 53.3 [42.2, 61.9] |  |
| cost units, Sonnet | 3 | pruned | 6.0 [2.3, 10.3] | 5.8 [2.9, 8.8] | 53.2 [42.1, 61.8] |  |
| genetic programming | 1 | best | 1.3 [-2.7, 5.9] | 1.7 [0.3, 3.5] | 50.9 [40.0, 59.3] |  |
| genetic programming, full grammar | 1 | best | 2.4 [-0.7, 6.4] | 1.9 [-1.4, 5.1] | 51.2 [39.7, 60.1] | 10.0 (median 6.0) |
| genetic programming, full grammar | 1 | pruned | 2.5 [-0.6, 6.5] | 2.0 [-1.3, 5.2] | 51.3 [39.8, 60.2] |  |
| genetic programming, full grammar | 2 | best | 5.4 [2.3, 9.2] | 5.0 [2.4, 7.7] | 52.7 [41.7, 61.1] | 8.0 (median 4.8) |
| genetic programming, full grammar | 2 | pruned | 5.3 [2.1, 9.1] | 4.9 [2.1, 7.7] | 52.7 [41.6, 61.1] |  |
| genetic programming, full grammar | 3 | best | 5.8 [2.5, 9.8] | 5.6 [3.2, 8.2] | 53.0 [42.2, 61.3] | 7.5 (median 4.5) |
| genetic programming, full grammar | 3 | pruned | 5.7 [2.3, 9.7] | 5.5 [3.0, 8.1] | 52.9 [42.1, 61.3] |  |
| raw fields, Sonnet | 1 | best | 5.8 [2.0, 10.1] | 5.5 [2.4, 8.7] | 53.1 [42.0, 61.5] |  |
| raw fields, Sonnet | 1 | short | 7.0 [3.6, 11.0] | 6.7 [3.8, 9.6] | 53.7 [42.9, 62.0] |  |
| raw fields, Sonnet | 2 | best | 6.3 [0.7, 11.3] | 6.1 [1.0, 10.1] | 53.4 [42.2, 61.9] | 8.9 (median 6.0) |
| raw fields, Sonnet | 2 | short | 5.7 [1.4, 10.1] | 5.5 [1.8, 8.7] | 53.0 [42.0, 61.5] |  |
| raw fields, Sonnet | 3 | best | 6.9 [3.0, 11.0] | 6.5 [3.1, 9.8] | 53.6 [42.8, 61.9] |  |
| raw fields, Sonnet | 3 | short | 4.3 [0.7, 7.7] | -0.2 [-13.6, 8.4] | 50.7 [40.2, 59.5] |  |

Two arms, best rules, mean over the seeds: relative difference of the mean normalized cost, % (positive: the second arm is dearer)
| First | Second | Seeds | Difference |
|---|---|---|---|
| cost units, Sonnet | raw fields, Sonnet | 3, 3 | 0.9 [-1.5, 4.1] |
| cost units, Sonnet | cost units, Haiku | 3, 3 | 1.7 [-0.3, 4.3] |
| cost units, Haiku | no prices, Haiku | 3, 3 | 19.9 [13.1, 28.2] |
| cost units, Sonnet | genetic programming | 3, 1 | 6.3 [3.6, 9.2] |
| cost units, Sonnet | no prices, Haiku | 3, 3 | 21.9 [14.0, 32.7] |

Smaller of the two savings per seed, worst to best: 6.81% (seed 3), 8.27% (seed 1), 8.27% (seed 2); median 8.27%

| Run | Calls | Valid | Rejected before tuning | CPU s per tuned structure, median | USD | Rules in cost units (a decision quantity, or F with a belief and a price) |
|---|---|---|---|---|---|---|
| no prices, Haiku, seed 1 | 300 | 292 | 15 | 15 | 0.55 | 0% |
| no prices, Haiku, seed 2 | 300 | 294 | 17 | 18 | 0.55 | 0% |
| no prices, Haiku, seed 3 | 300 | 292 | 12 | 16 | 0.55 | 0% |
| cost units, Haiku, seed 1 | 300 | 292 | 3 | 36 | 0.54 | 100% |
| cost units, Haiku, seed 2 | 300 | 297 | 9 | 37 | 0.56 | 100% |
| cost units, Haiku, seed 3 | 300 | 297 | 3 | 34 | 0.54 | 100% |
| cost units, Gemma 4 12B, seed 1 | 300 | 260 | 13 | 34 | 0.00 | 100% |
| cost units, Gemma 4 12B, seed 2 | 300 | 267 | 27 | 36 | 0.00 | 100% |
| cost units, Gemma 4 12B, seed 3 | 300 | 252 | 19 | 34 | 0.00 | 100% |
| cost units, EvoIM-12B, seed 1 | 300 | 268 | 43 | 23 | 0.00 | 86% |
| cost units, EvoIM-12B, seed 2 | 300 | 281 | 42 | 22 | 0.00 | 82% |
| cost units, EvoIM-12B, seed 3 | 300 | 270 | 44 | 21 | 0.00 | 76% |
| cost units, Sonnet, seed 1 | 100 | 98 | 1 | 123 | 4.03 | 100% |
| cost units, Sonnet, seed 2 | 100 | 99 | 0 | 112 | 3.86 | 100% |
| cost units, Sonnet, seed 3 | 100 | 100 | 0 | 121 | 4.00 | 100% |
| genetic programming, seed 1 | 150 | 150 | 0 | 67 | 0.00 | 95% |
| genetic programming, full grammar, seed 1 | 300 | 300 | 0 | 91 | 0.00 | 95% |
| genetic programming, full grammar, seed 2 | 300 | 300 | 0 | 90 | 0.00 | 96% |
| genetic programming, full grammar, seed 3 | 300 | 300 | 0 | 68 | 0.00 | 98% |
| raw fields, Sonnet, seed 1 | 100 | 100 | 0 | 66 | 3.94 | 98% |
| raw fields, Sonnet, seed 2 | 100 | 99 | 0 | 65 | 3.77 | 99% |
| raw fields, Sonnet, seed 3 | 100 | 100 | 0 | 63 | 4.05 | 98% |
