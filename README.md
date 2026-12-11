# PSCA-WR

**PSCA-WR: Projector-State Coupled Adaptation for Parameter-Efficient Fine-Tuning of State Space Models**

PSCA-WR jointly adapts the scan input and state-write/read quantities of selective state space models through a shared token-conditioned signal. This repository provides training code and experiment configurations for Mamba-1, Mamba-2, and Jamba on GLUE, DART, SAMSum, and Spider.

## Installation

Requirements: Linux, Python 3.10, and a compatible CUDA GPU and toolkit. Run all commands from the repository root.

```bash
# Mamba-1 and Jamba
bash scripts/setup_environment.sh mamba1
source .venv/bin/activate

# Mamba-2 (separate environment)
bash scripts/setup_environment.sh mamba2
source .venv-mamba2/bin/activate
```

Dependencies are pinned in `requirements.txt` and the setup script. Do not install the bundled `src/mamba` package in the Mamba-2 environment. Authenticate with Hugging Face if the selected model requires access approval.

## Data Preparation

Download Spider 1.0 from the official project and extract it to `data/raw/spider/`. Then prepare the datasets:

```bash
python scripts/prepare_data.py --download-only
```

To prepare only selected datasets:

```bash
python scripts/prepare_data.py --datasets glue dart --download-only
```

For a custom data directory, pass `--data-dir` and set `SSM_DATA_ROOT` to the same path before training. Tokenized caches are built automatically during training; clear the affected tokenized caches when switching tokenizers or preprocessing settings.

## Training

All experiments use the same entry point. Model settings, hyperparameters, and output directories are defined in the YAML files under:

```text
cfg/final/exps/<backbone>/<dataset>/<method>.yaml
```

| Backbone | Datasets |
| --- | --- |
| `mamba-130m`, `mamba2-130m` | GLUE, DART |
| `mamba-1.4b`, `mamba2-1.3b` | SAMSum, Spider |
| `mamba-2.8b` | Spider |
| `jamba-tiny` | GLUE |
| `jamba-mini` | Spider |

### PSCA-WR

```bash
python train.py --cfg cfg/final/exps/mamba-130m/glue_rte/psca_wr.yaml
python train.py --cfg cfg/final/exps/mamba2-130m/dart/psca_wr.yaml
python train.py --cfg cfg/final/exps/jamba-tiny/glue_rte/psca_wr.yaml
python train.py --cfg cfg/final/exps/jamba-mini/spider/psca_wr.yaml
```

### PSCA-WR + Projector LoRA

Use the dedicated `psca_wr_lora.yaml` configurations for Mamba-1:

```bash
python train.py --cfg cfg/final/exps/mamba-130m/glue_rte/psca_wr_lora.yaml
```

Use `--resume` to resume supported checkpointed runs or `--overwrite` to restart an existing run (deletes its previous output directory). Jamba GLUE runs support restart only. Completed runs write `results.json` to the configured output directory.

### Evaluation and reproducibility

| Dataset | Evaluation split | Metrics |
| --- | --- | --- |
| GLUE | Validation | Matthews correlation (CoLA), accuracy (others) |
| DART | Development | METEOR, BLEU |
| SAMSum | Test | ROUGE-1/2/L |
| Spider | Development | Execution accuracy |

GLUE retains SOT's out-of-class prediction filtering. SAMSum uses ROUGE without stemming; use `--val_data_split val` and a separate output directory for hyperparameter selection. Spider follows the SOT-derived SQL evaluator without a per-query timeout or row cap; evaluate on disposable database copies in an isolated job. The Jamba-Mini Spider configuration uses 4-bit NF4 loading and enables Mamba kernels.

This release includes main PSCA-WR and joint LoRA configurations, not baseline, ablation, or multi-seed configurations. The environment and cleaned-up implementation are release targets, not a verified exact reconstruction of historical runs; initialization and older checkpoint compatibility may differ. Full GPU reproduction and historical score equivalence remain unverified.

Run the CPU-oriented regression tests in the Mamba-1/Jamba environment:

```bash
python -m pytest -q unit_tests
```

## Citation

If you use this code, please cite the PSCA-WR paper: *PSCA-WR: Projector-State Coupled Adaptation for Parameter-Efficient Fine-Tuning of State Space Models* (AAAI 2027).

## Acknowledgements

The training, generation, dataset, and scan infrastructure builds on [SOT](https://github.com/furiosa-ai/ssm-state-tuning/tree/2cff98578668cd02ca1729f18f9f8ada05303aa6), [Mamba](https://github.com/state-spaces/mamba), and shared infrastructure also found in [ssm-peft](https://github.com/furiosa-ai/ssm-peft). The PSCA-WR adapters are separate from the original SOT/SDT adaptation algorithms. The bundled Mamba license is available at `src/mamba/LICENSE`. Dataset use is subject to the original licenses and terms.
