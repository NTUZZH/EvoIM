# Proposal test of evoim12b

Criteria: **met**

Answers per model: 2544 of 2544; 544 prompt texts, 18 settings, 2 answers per stored request.

For comparison, not part of the criteria: the 1272 answers of the base model in its searches, one per request, have 14.5% large gains and 90.7% valid answers.

| Measure | gemma-4-12b | evoim12b |
|---|---|---|
| valid and more than 5% below the best shown parent | 15.9% | 25.9% |
| valid | 90.6% | 92.0% |
| valid and tuned | 70.2% | 68.0% |
| below the best shown parent | 28.7% | 37.0% |
| distinct structures among the programs | 95.9% | 98.7% |
| structure of a shown parent | 0.5% | 0.9% |

Ratio of the first line: **1.630**. 90% interval by bootstrap in every setting over searches: 1.555 to 1.716 (used in the criteria); over prompt texts: 1.466 to 1.846.

- ratio of the shares at least 1.3: yes
- lower 90% limit above 1.0: yes
- valid share at most 5 points lower: yes

| Setting | answers | gemma-4-12b, large gain | evoim12b, large gain | gemma-4-12b, valid | evoim12b, valid |
|---|---|---|---|---|---|
| struct_uc_50 | 148 | 18.9% | 29.1% | 91.2% | 98.0% |
| struct_uc_50_cc | 144 | 14.6% | 20.8% | 87.5% | 94.4% |
| struct_uc_100 | 148 | 20.3% | 26.4% | 89.2% | 99.3% |
| struct_uc_100_cc | 148 | 14.2% | 29.1% | 88.5% | 93.2% |
| struct_c_50 | 156 | 23.1% | 35.9% | 91.7% | 94.9% |
| struct_c_50_cc | 124 | 18.5% | 34.7% | 91.1% | 98.4% |
| struct_c_100 | 124 | 26.6% | 27.4% | 87.1% | 95.2% |
| struct_c_100_cc | 120 | 36.7% | 44.2% | 88.3% | 99.2% |
| owf_25 | 170 | 14.1% | 35.9% | 95.9% | 97.1% |
| owf_25_cc | 124 | 22.6% | 35.5% | 95.2% | 94.4% |
| owf_25_per_level | 112 | 31.2% | 51.8% | 96.4% | 93.8% |
| owf_50 | 144 | 12.5% | 29.2% | 95.8% | 96.5% |
| owf_50_cc | 128 | 19.5% | 30.5% | 94.5% | 96.1% |
| owf_50_per_level | 102 | 25.5% | 52.0% | 95.1% | 96.1% |
| Cologne-v1 | 130 | 1.5% | 1.5% | 85.4% | 82.3% |
| Cologne-v1-critical-budget | 120 | 3.3% | 8.3% | 84.2% | 83.3% |
| Cologne-v1-moderate-budget | 208 | 1.0% | 2.9% | 83.7% | 77.4% |
| Cologne-v1-unconstrained | 194 | 2.6% | 2.1% | 93.3% | 78.4% |
