# EvoIM

Code, rules, and results of the paper "Policies You Can Read: Evolving Portable Inspection and Maintenance Rules with Large Language Models" by Ziheng Zhang.

EvoIM (Evolutionary Inspection and Maintenance) is a computational framework in which a large language model evolves inspection and maintenance rules written as short programs, guided by their simulated cost after an optimizer has tuned their constants. Its core method, population-level rule evolution, searches for one portable rule across systems that differ in type, size, prices, and deterioration. The rule weighs risk against inspection and repair prices in cost units, so it applies to new systems with its structure and constants unchanged. The same search also finds rules for single *k*-out-of-*n* systems, wind farms, and road networks. The paper evaluates the portable rules on 50 unseen systems and the rules for single systems in 43 settings of two open benchmarks, in comparison with expert heuristics, hand-written rules, genetic programming, published learned policies, and optimal references. EvoIM-12B is an open-weight language model trained to propose such rules.

## Contents

| Folder | Content |
|---|---|
| `evoim/` | The package: simulators (`envs`), rule language (`program.py`), tuner, archive, search loop, population search (`population`), prompts, estimated deterioration models (`dwm`), fine-tuning (`finetune`), and compared methods (`baselines`) |
| `configs/` | Search options and engine files of the language models |
| `scripts/` | Command-line scripts for searches, evaluation, compared methods, and studies |
| `results/population/` | Portable rules of all seeds and variants (`rules/`), their costs on the unseen systems, and the task cards |
| `results/pilot/` | Training and unseen systems (`systems.csv`) and the tuned hand-written rules |
| `results/main/`, `results/study/`, `results/study_ext/` | Rules and costs in the benchmark settings |
| `results/dwm/` | Rules tuned or searched in estimated deterioration models |
| `data/finetune/` | Training data of EvoIM-12B |
| `results/finetune/` | Proposal test, searches, and training logs of EvoIM-12B |
| `results/reference/`, `results/baselines/` | Published costs of learned policies and optimal references |
| `paper/figures/`, `paper/tables/`, `paper/supplement/` | Figure and table scripts (`paper/figures/src`) and their output |
| `supplemental/` | Supplemental Materials of the paper |
| `tests/` | Tests |

The rule printed in the paper is `results/population/rules/population_cost__population__full__claude-sonnet-5-6__s3__pruned.py`.

## Installation

The code runs with Python 3.11 on Linux.

```
pip install -r requirements.txt
```

The simulators read the deterioration models and the road networks from the code of two open benchmarks, IMP-MARL and IMP-act. The commits used are listed in `docs/THIRD_PARTY_COMMITS.txt`. Clone the two repositories into the folder `third_party`, or set the environment variable `EVOIM_THIRD_PARTY` to the folder that holds them:

```
git clone https://github.com/moratodpg/imp_marl.git third_party/imp_marl
git -C third_party/imp_marl checkout f6ee772ea4ec97be174360aa64faab18cb1e1dad
git clone https://github.com/AI-for-Infrastructure-Management/imp-act.git third_party/imp-act
git -C third_party/imp-act checkout a8e891a4f8dcbc667b74ea053017e04875703932
```

`scripts/final_eval.py` evaluates road networks with the official code and uses `imp-act-JaxMARL` as well.

The tests need neither the benchmarks nor a language model:

```
python -m pytest tests
```

## Rebuilding the figures and tables

The scripts read the result files and write to `paper/figures`, `paper/tables`, and `paper/supplement`:

```
python paper/figures/src/make_tables.py
python paper/figures/src/make_settings_table.py results/main/settings_final.csv
python paper/figures/src/fig_unseen.py
python paper/figures/src/fig_portability.py
python paper/figures/src/fig_effort.py
python paper/figures/src/fig_records.py
python paper/figures/src/fig_settings.py results/main/settings_final.csv
python scripts/finetune/paper_numbers.py
python paper/figures/src/fig_model.py
```

The script `check_sources.py` in the same folder then compares the plotted and tabulated values with the result tables.

Three scripts also simulate systems and need IMP-MARL:

```
python paper/figures/src/fig_quantities.py
python paper/figures/src/fig_rule.py
python paper/figures/src/make_decision_table.py
```

The figures are set in TeX Gyre Termes. Its font files are in `paper/figures/fonts` and are distributed under the GUST Font License (http://tug.org/fonts/licenses/GUST-FONT-LICENSE.txt).

## Applying the portable rule to a system

A system is described by its type, size, prices, speed of deterioration, and detection quality, where the factors multiply the values of the benchmark. The following program simulates the printed rule on a system of 10 components that works as long as 9 of them work, with inspections at twice the benchmark price:

```python
from pathlib import Path

from evoim.evaluator import evaluate
from evoim.population import search
from evoim.population.envs import System
from evoim.program import load_program

name = "population_cost__population__full__claude-sonnet-5-6__s3__pruned.py"
rule = load_program(Path("results/population/rules", name).read_text())
system = System("example", "struct_uc", n=10, k=9, campaign=False, inspect_factor=2.0)
result = evaluate(rule, None, search.make_env(system), 2000, "score")
print(f"{result.mean:.2f} (standard error {result.se:.2f})")
```

Wind farms use the type `owf`, with `n` equal to twice the number of turbines and `k=0`. The simulated horizon and the prices without a factor are those of the benchmark. To print the rule and check that it takes the same actions as the stored one on all training and unseen systems, run

```
python scripts/population/printed_rule.py
```

## Running a search

A search for one setting needs the name of the setting, a seed, and an engine file. The scripted engine returns canned answers and serves to test the installation:

```
python scripts/run_search.py --setting owf_1 --seed 1 --engine configs/engines/scripted.yaml --calls 8
```

Any server with an OpenAI-compatible endpoint can take its place, for example a local server for Gemma 4 12B:

```
python scripts/run_search.py --setting owf_1 --seed 1 --engine configs/engines/gemma.yaml --base-url http://127.0.0.1:8000/v1
```

For another model, copy an engine file and change `name`, `model`, `base_url`, and, for a paid service, `api_key_env`, the prices, and the spending limit `cap_usd` (`configs/engines/api_example.yaml`). The key is read from the environment variable. The same command continues a stopped search. The names of the 43 settings are the rows of `results/main/settings_final.csv`, and `scripts/campaign.py` runs a list of searches:

```
python scripts/campaign.py scripts/campaigns/main_light.yaml --dry-run
```

The search for a portable rule on the 12 training systems takes the address of the server from the engine file, here a copy of `configs/engines/gemma.yaml` with another `base_url`:

```
python scripts/population/run_search.py --fields cost --seed 1 --engine my_engine.yaml --calls 100
```

The option `--fields raw` gives the variant without decision quantities and `--fields belief` the one without prices. The searches for a portable rule with Claude Haiku 5.5 and Gemma 4 12B evaluate 300 structures with a smaller tuning budget. For Gemma 4 12B, the local server must accept prompts and answers of 12,288 tokens in total:

```
python scripts/population/run_search.py --fields cost --profile population300 --starts 1 --evaluations 300 --seed 1 --engine configs/engines/gemma.yaml --calls 300
```

For Claude Haiku 5.5, the engine file is `scripts/population/haiku.yaml`. `scripts/population/score.py` tunes the constants of the best rule of such a search again with the full budget and evaluates the rule on the 50 unseen systems:

```
python scripts/population/score.py population_cost__population300__full__gemma-4-12b__s1 --steps best
```

The costs are stored in `results/population/scores`, where the files of the searches in the paper are already present. A stored cost is kept, so a new search needs another seed or another `name` in the engine file. `scripts/population/run_gp_full.py` runs genetic programming on the same training systems. Rules and logs of a search are written to `runs/`.

## EvoIM-12B

EvoIM-12B is Gemma 4 12B with a low-rank adapter, trained on relabeled search records to propose inspection and maintenance rules. A relabeled record pairs a stored request that shows weak parent rules with a much better rule that the searches found for the same system.

The scripts expect the base model, the instruction-tuned Gemma 4 12B, in `~/models/gemma-4-12b-it`. Training needs PyTorch 2.11.0 and the packages of `requirements_finetune.txt` in addition to `requirements.txt`. The adapter was served with vLLM 0.27.1 from an environment of its own.

**Numbers of the paper.** The following command computes all numbers and tables on EvoIM-12B from the result files and prints every number with its source:

```
python scripts/finetune/paper_numbers.py
```

**Training data.** The training and validation examples are in `data/finetune`, and `manifest_relabeled.json` lists the limits, the counts per setting, and the checksums. All answers in them were written by Gemma 4 12B. To build such a data set from new searches, start a server for Gemma 4 12B at the address in `configs/engines/gemma.yaml`, run the searches in the 23 training settings, and relabel their records:

```
python scripts/campaign.py scripts/campaigns/main_light.yaml
python scripts/campaign.py scripts/campaigns/study_gemma.yaml
python scripts/campaign.py scripts/campaigns/study_c10.yaml
python scripts/finetune/build_relabeled.py
```

The third campaign also contains searches with Claude Haiku 5.5, which need an API key and can be deleted from the file. The last command replaces the files in `data/finetune` and accepts only searches that were run with the same version of the package.

**Training.** The option `--dry-run` passes two examples through all steps on the CPU with a small random model, and `--probe` measures memory and speed on the GPU:

```
python scripts/finetune/train_adapter.py scripts/finetune/configs/evoim12b.yaml --dry-run
python scripts/finetune/train_adapter.py scripts/finetune/configs/evoim12b.yaml --probe
python scripts/finetune/train_adapter.py scripts/finetune/configs/evoim12b.yaml
```

Training needs one GPU with 35 GiB of free memory. In our run on a 48 GB GPU that was shared with other programs, the process reserved up to 29.4 GiB, and the 306 updates took about 8 hours. The adapters for the server are written to `runs/finetune/evoim12b/epoch_*/serve`. The paper uses `epoch_1`, because the validation loss was not lower after the second epoch.

**Serving.** One server offers the base model as `gemma-4-12b-it` and the adapter as `evoim12b`. In our runs it was limited to 20 GiB of GPU memory, of which 4.4 GiB were the cache:

```
VLLM_USE_V2_MODEL_RUNNER=0 VLLM_USE_FLASHINFER_SAMPLER=0 vllm serve ~/models/gemma-4-12b-it \
  --served-model-name gemma-4-12b-it --host 127.0.0.1 --port 8128 --quantization fp8_per_tensor \
  --language-model-only --max-model-len 12288 --max-num-seqs 16 --max-num-batched-tokens 1024 \
  --kv-cache-memory-bytes 4724464025 --enable-prefix-caching --reasoning-parser gemma4 --generation-config vllm \
  --enable-lora --max-loras 1 --max-lora-rank 16 --lora-modules evoim12b=runs/finetune/evoim12b/epoch_1/serve
```

**Evaluation.** The proposal test and the comparison of the searches use the searches of Gemma 4 12B in the held-out settings, which `study_gemma.yaml` and `main_large.yaml` run. With both models on the server, the first command below runs the proposal test, the second the 60 searches with EvoIM-12B, and the third computes the costs after 100 calls, the calls to the target, and the failed searches:

```
python scripts/finetune/proposal_test.py scripts/finetune/engines/base.yaml scripts/finetune/engines/evoim12b.yaml
python scripts/campaign.py scripts/finetune/campaigns/eval_evoim12b.yaml
python scripts/finetune/eval_searches.py
```

`scripts/finetune/rules_at_budget.py` then selects the rule that every search reports after 100 calls. `scripts/final_eval.py --rules results/finetune/rules_at_100.jsonl` evaluates these rules on the test episodes, and `scripts/finetune/final_at_budget.py` summarizes the costs. These scripts write to `results/finetune` and replace the files of the paper there. They do not rewrite `eval_progress.csv`, so `paper_numbers.py` applies to the searches of the paper.

The files use the following names:

| Name in the files | Name in the paper |
|---|---|
| `base`, `gemma-4-12b` | Gemma 4 12B, the base model |
| `evoim12b` | EvoIM-12B |
| `variant_stored` | Variant without relabeling, trained on stored answers |
| `variant_added` | Second variant in Section S6 of the Supplemental Materials, trained on the stored answers and answers of DeepSeek V4.1 Flash |

`eval_runs.csv` holds one row per search and `eval_progress.csv` the calls that lowered the cost of a search. `eval_summary.csv` and `eval_paired.csv` compare each model with the base model, `proposal_test/` holds the scored answers of the proposal test, and `training/` the configuration and the loss of the training runs. `scripts/finetune/build_dataset.py` collects the stored answers on which the variants are trained.

## Result files

Costs are expected total discounted costs in the units of the benchmarks. `results/main/settings_final.csv` holds one row per benchmark setting, `results/main/summary_final.csv` one row per search, and `results/main/engines_final.csv` the searches with Claude Haiku 5.5 and Claude Sonnet 5.6. `results/population/per_system.csv` holds the costs of all portable, genetic-programming, and hand-written rules on the 50 unseen systems, `results/population/failure_price.csv` the response of the printed rule to a higher failure price on the training systems, `results/population/arms.csv` their means for each language model and seed, `results/population/curves.csv` the lowest population cost after each proposed structure, and `results/population/far.csv` the costs on the 50 systems outside the training ranges. In these files, `struct_uc` and `struct_c` denote independent and correlated *k*-out-of-*n* systems and `owf` wind farms, `_cc` marks a campaign price and `_per_level` the per-level accounting, and the hand-written rules have the names `R-raw` (belief threshold), `R-money` (risk threshold), `R-cb` (cost-benefit), `R-cb+risk` (with shared risk), and `R-cb+cap` (with limited inspections).

## Benchmarks

- IMP-MARL: https://github.com/moratodpg/imp_marl. The published training runs of the learned policies are in the Zenodo record 8032339.
- IMP-act: https://github.com/AI-for-Infrastructure-Management/imp-act

## License

The code and the result files are released under the Apache License, Version 2.0 (see `LICENSE`). The fonts in `paper/figures/fonts` and the benchmarks have their own licenses.

## Citation

Ziheng Zhang, "Policies You Can Read: Evolving Portable Inspection and Maintenance Rules with Large Language Models" (citation to be added on publication). Release v1.0.0 of https://github.com/NTUZZH/EvoIM accompanies the paper.
