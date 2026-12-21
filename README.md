# Fairness Capacity of Trained Models and Basin-Constrained Debiasing in Federated Learning

Code and run logs for the paper. The paper asks how much of a group-fairness gap can be removed from a
model that is already trained without leaving its loss basin, i.e. while keeping the training loss within
a slack ε of its value. It has two parts:

* **Capacity theory.** Under a local quadratic model, the basin of a trained model θ\* is a shifted
  ellipsoid. The fraction of the gap that can be removed at slack ε, and the *price* (the slack needed to
  remove all of it), have closed forms. These depend on the gradient and curvature at θ\*, including the
  *free slack* φ = ½ γᵀH⁻¹γ that an unconverged model still has (Theorem 1, Corollaries 1 and 3).
* **Fed-BCD.** Basin-constrained debiasing in federated learning. Starting from a FedAvg model, the
  clients take fairness steps while the server certifies the guard loss with exact secure sums before it
  releases a checkpoint. The sums go through secure aggregation or threshold BFV (OpenFHE). There are two
  rules: the switching rule and the penalty rule.

Everything that produces a number, table or figure in the paper or its supplement is here.

## Layout

```
src/
  fedlora/    federated RoBERTa-LoRA on Bias in Bios: data, LoRA, aggregation rules, fairness metrics, FL loop
  capacity/   capacity of the basin: Bios-LoRA pilot and capacity (basin, capacity, curv, mc), predicted vs
              achieved capacity (cap_corr, cap_central), joint price (cap_multi), free slack, undercut probe
  fedbcd/     tabular / frozen-feature models with exact Hessians (acs), centralized baselines,
              Fed-BCD and all federated baselines (fed_acs, fed_lora), hybrids and per-client debiasing
  features/   frozen feature extraction (CLIP for CelebA, MPNet for Bias in Bios)
  fhe/        threshold-BFV secure aggregation (OpenFHE) and its cost table
  report/     tables and analyses computed from results/ (CPU only)
scripts/
  fedlora/ capacity/ fedbcd/   launchers (bash) for the GPU runs, grouped like src/
  figures/                     paper figures, computed from results/
results/      per-run logs (log.jsonl, args.json, ...) and the aggregated JSON files the tables read
out/          generated tables (.tex) and figures (.pdf), created by the report and figure scripts
```

The git history follows the project. Each commit adds one idea that was tested, on the day it was
tested. The pilots that were not kept (e.g. the descent and preconditioning runs) are in the history too.

## Setup

Python 3.12 and a CUDA GPU are needed for the training runs. The tables and figures need only a CPU.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The launchers call `${PYTHON:-python}`, so either activate the environment or set `PYTHON=/path/to/python`.
They were written for a machine with two GPUs and set `CUDA_VISIBLE_DEVICES` (0 or 1) themselves.
Adapt these lines to your machine. Logs of the launchers go to `logs/`.

**Optional, for the FHE table:** build the [openfhe-python](https://github.com/openfheorg/openfhe-python)
bindings (v1.5.1 was used) and put the built package under `extern/pyfhe/`. Then run the FHE code with
`PYTHONPATH=extern/pyfhe`.

## Data

Data goes to `data/` and is not part of the repository.

| Setting | Source | How |
|---|---|---|
| ACSIncome, ACSPubCov (50 states as clients) | US Census ACS PUMS 2018 | downloaded automatically by `folktables` into `data/acs/` |
| Adult | UCI Adult | put `adult.data` and `adult.test` in `data/adult/` |
| CelebA (CLIP ViT-B/32 features) | HF `flwrlabs/celeba` | `python -m src.features.celeba_feats` → `data/celeba_clip.pt` |
| Bias in Bios, frozen features (MPNet) | HF `LabHC/bias_in_bios` | `python -m src.features.bios_feats` → `data/bios_mpnet.pt` |
| CelebA images for CelebA-LoRA (224×224 uint8, 30 GB) | HF `flwrlabs/celeba` | `python -m src.features.celeba_pixels` → `data/celeba_px224.u8` (after `celeba_feats`, same row order) |
| Bias in Bios, RoBERTa-LoRA | HF `LabHC/bias_in_bios` | tokenized and cached automatically by `src/fedlora/data.py` |

## Reproducing the paper

### Tables and figures from the shipped results (CPU, a few minutes)

Run from the repository root. Each command writes to `out/` and/or prints the numbers quoted in the text.

| Paper | Command |
|---|---|
| Figure 1 (teaser) | `python scripts/figures/fig_teaser.py` |
| Table 1 (Fed-BCD over threshold BFV) | `python -m src.fhe.fhe_table` |
| Table 2 (capacity at centralized models) | `python -m src.report.cap_central_table` |
| Figure 2 (Bios-LoRA capacity, flatness) | `python scripts/figures/fig_capacity.py` |
| SAM vs ERM basins, removed fraction (Sec. 6) | `python -m src.report.sam_probe` |
| Figure 3 (achieved vs predicted capacity) | `python scripts/figures/fig_basin_pred.py` |
| Table 3 (federated results, matched budget) | `python -m src.report.main_table` |
| Table 4 (equalized odds, joint price) | `python -m src.report.cap_multi_table` |
| Table 5 (rank correlation of price predictors) | `python -m src.report.price_ordering` |
| Figure 4 (predicted price vs needed slack) | `python scripts/figures/fig_basin_price.py` |

Supplement:

| Supplement | Command |
|---|---|
| Undercut check (price with a 10× budget) | `python -m src.report.undercut_table` |
| Centralized validation per seed | `python -m src.report.cap_central_table` |
| Free slack measured directly | `python -m src.report.free_slack_table` |
| Certified checkpoints at or below the trained loss | `python -m src.report.below_lstar` |
| Fed-BCD from a converged FedAvg model | `python -m src.report.conv_table` |
| Removable vs removed fraction at the FedAvg models | `python -m src.report.capcor_tex` |
| Per-client debiasing | `python -m src.report.lft_table` |
| Composition with FedFB | `python -m src.report.compose_table` |
| Federated fine-tuning with local steps | `python -m src.report.ft_table` |
| Five seeds | `python -m src.report.pairs5` |
| Standard deviations of Table 3 | `python -m src.report.main_table_std` |
| One run instead of the grid | `python -m src.report.single_run` |
| Frozen Bios (moved from Table 3) | `python -m src.report.main_table` (writes `out/tab_fed_bios.tex`) |
| Adult, Dirichlet(5) | `python -m src.report.main_table` (writes `out/tab_fed_dir5.tex`) |
| Unrestricted selection | `python -m src.report.w3_table && python -m src.report.w3_tex` |
| Fairness–accuracy trade-off figure | `python -m src.report.fed_report` |
| Self- vs oracle-report reweighting (FADE, Bios-LoRA) | `python -m src.report.selfrep_table` |
| CelebA-LoRA, fine-tuned vision encoder (supplement) | `python -m src.report.lora_celeba_table` |
| Accuracy cost of exact equal opportunity on CelebA targets | `python -m src.report.eo_cost` |

`main_table` writes `results/fed_acs/main_table.json`, and several supplement tables read it, so run it
first.

### Training runs (GPU)

The launchers record the exact configurations. The main pipeline is:

1. **Federated runs on frozen features and tabular data.** `scripts/fedbcd/run_fed_{acs,pubcov,adult,celeba,bios}.sh`
   train the FedAvg start model (Phase 1) and the baselines.
   - `run_fed_final.sh` (Fed-BCD switching rule) and `run_fed_pen.sh` / `run_fed_w3*.sh` (penalty rule
     and attribute-at-client baselines) continue from the saved `theta_fedavg.pt`.
   - `run_bck.sh`, `run_ploc.sh` and `run_smalleps.sh` rerun the baselines with checkpoints for the
     matched selection budget.
   - `run_seeds34.sh` and `run_long34.sh` add seeds 3 and 4.
2. **Federated RoBERTa-LoRA.** `scripts/fedbcd/run_fed_lora.sh`, then `run_fed_lora_w3.sh`.
   CelebA-LoRA (CLIP ViT-B/32 with LoRA, same clients as CelebA): `run_lora_celeba.sh`, then
   `run_lora_celeba_e01.sh` (switching rule at ε = .01 and penalty weight 30).
   CelebA-LoRA in Table 3 (target Brown_Hair, `--target`): `run_lora_celeba_brown.sh`, whose header states the target rule.
3. **Capacity at the FedAvg models.**
   - `python -m src.capacity.cap_corr` gives the predicted vs achieved capacity, and
     `scripts/fedbcd/run_conv.sh` (seed 0) and `run_conv_s12.sh` (seeds 1-2) start from a converged model,
     analysed by `python -m src.capacity.conv_start`.
   - `scripts/capacity/run_cap_central.sh` checks near-stationary centralized models.
   - `run_cap_multi.sh` computes the joint price, `run_free_slack.sh` the free slack, and
     `run_undercut.sh` runs the long probes.
4. **Bios-LoRA capacity and flatness.** `scripts/capacity/run_cap.sh`, `run_curv.sh` and `run_mc.sh`.
5. **FHE cost.** `PYTHONPATH=extern/pyfhe python -m src.fhe.fhe_agg --help`.

Each run writes `results/<family>/<tag>/log.jsonl`. Every record holds the method, the round, and the
selection and test metrics. Fed-BCD records also hold the certified guard loss. The report scripts only
read these logs.

## Results shipped

`results/` holds every per-run log (`log.jsonl`, `rounds.jsonl`, `methods.jsonl`, `args.json`,
`final.json`, ...) and the aggregated JSON files, about 60 MB of text. Model checkpoints (`*.pt`) are not
included. Re-running a report script can change some older aggregated files (e.g.
`results/fed_acs/budget_table.json`, `pen_ablation.json`). These were written before later runs were
added to the same logs, and they are not used by the paper.
