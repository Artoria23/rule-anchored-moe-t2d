# Rule-Anchored Mixture of Experts for Subgroup-Aware Diabetes and Dysglycemia Classification

Implementation of the rule-anchored mixture of experts (MoE) framework for subgroup-aware
diabetes and dysglycemia classification across BRFSS and NHANES. Each survey has its own outcome,
predictor set, and separately trained model (BRFSS primary, BRFSS 2021 temporal, and NHANES
temporal workflows under `notebooks/`).

## Data sources

- Primary 2015 BRFSS G1 and G2 splits (`N = 84,145` and `143,892`) use the public 2015
  21-predictor BRFSS extract, whereas unified [CDC BRFSS annual files](https://www.cdc.gov/brfss/annual_data/annual_data.htm)
  (2015, 2017, 2019, and 2021; `2015 LLCP` G1/G2: `92,829` / `132,785`) supply cross-wave G0 and
  2021 temporal harmonization.
- [CDC/NCHS continuous NHANES files](https://wwwn.cdc.gov/nchs/nhanes/continuousnhanes/default.aspx?Cycle=2017-20)
  supply the components for cycles C–J (2003–2018).

Download the official survey files from the CDC pages above. [DATA.md](DATA.md) specifies the harmonized input
columns, outcome definitions, and survey-specific age coding.

## Study splits

The age and BMI rule defines three clinical subgroups. Below BMI 27, `Age` bands 1–5 define
**G0** (young-lean) and bands 6–13 define **G1** (older-lean). G0 covers ages <45 years
(18–44) in BRFSS and <43 years in NHANES, where code 5 covers ages 38–42. G1 starts at
45 and 43 years, respectively. **G2** includes all ages with BMI ≥ 27.

**Primary BRFSS analysis.** G1 (`N = 84,145`) and G2 (`N = 143,892`) each used an outcome-stratified
40/30/30 split of the public 2015 21-predictor BRFSS extract. For G0, the study pooled the 2015,
2017, 2019, and 2021 waves at natural prevalence. The table shows the historical G0 counts reported
in the manuscript.

| G0 split | Records | Positives | Prevalence |
| --- | ---: | ---: | ---: |
| Training | 46,162 | 995 | 2.16% |
| Validation | 34,622 | 745 | 2.15% |
| Test | 34,622 | 745 | 2.15% |

`prepare_brfss.py` defaults to a stratified 40/30/30 split within each subgroup. When run on
unified CDC LLCP files (`2015 LLCP` G1/G2: `92,829` / `132,785`), and because the four G0 waves are
pooled before splitting, counts differ from the historical primary splits. Leave
`--g0-target-prevalence` unset to preserve natural prevalence.

**Temporal evaluations.** The validation and test periods are strictly later than training.

| Analysis | Training | Validation | Test |
| --- | --- | --- | --- |
| BRFSS out-of-time | 2015 + 2017 | 2019 | 2021 |
| NHANES | 2003–2012 (C–G) | 2013–2014 (H) | 2015–2018 (I–J) |

All imputation and scaling statistics come from training data. `prepare_nhanes.py` retains
participants with missing `FastingInsulin`, including G0. It treats values outside 0.5–400 μU/mL
as missing and imputes them using the median of valid observations pooled across training subgroups.

## Model and Experimental Configurations

The table below summarizes the selected model and training settings used in the notebooks.

| Setting | BRFSS | NHANES |
| --- | --- | --- |
| Learning rate | 0.03 (grid `{0.005, 0.01, 0.02, 0.03}`) | 0.005 |
| Batch size | 512 (grid `{256, 512, 1024}`) | 64 (grid `{64, 128, 256}`) |
| `n_d = n_a` | 16 | 8 |
| `n_steps` | 4 | 3 |
| Relaxation `gamma` | 1.5 | 1.3 |
| Sparsity `lambda_sparse` | `1e-3` | `1e-3` |

Both surveys use the following settings.

- **Optimization.** Adam with `ReduceLROnPlateau` monitoring validation AUC-ROC (factor 0.5,
  patience 5), a 200-epoch cap, early stopping patience of 30 epochs, gradient-norm clipping
  at 1.0, and random seed 42.
- **Routing.** RouterNet is an MLP with two hidden layers of width 64, ReLU, and dropout 0.1.
  The rule-supervision weight decays linearly from 1.0 to 0.05 during the 20-epoch warm-up
  and stays at 0.05 thereafter.
- **Residual heads.** The TabNet anchor learns from all training records. Three subgroup heads
  use a detached trunk representation and zero-initialized readouts. They share a two-block GLU
  weight module independent of the trunk. The model adds the router-weighted sum of the three
  residuals to the anchor logits.

## Setup and data preparation

Use Python 3.11 or 3.12 in an isolated environment. Run these commands from the repository root.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The notebooks use CUDA when available and otherwise run on CPU. For GPU support, install the
appropriate PyTorch wheel for your system.

The BRFSS downloader retrieves the four annual XPT archives. For NHANES, list the required
component filenames and official URLs in a local CSV following
[the example manifest](config/nhanes_download_manifest.example.csv).

```powershell
python scripts/download_brfss.py
python scripts/download_nhanes.py --manifest data/raw/nhanes_download_manifest.csv
```

Harmonize the raw files according to [DATA.md](DATA.md) before running the preparation scripts.
The scripts expect the survey-specific CSVs below and write the notebook inputs under
`data/processed/{brfss,brfss_oot,nhanes}/`.

```powershell
python scripts/prepare_brfss.py --input data/raw/brfss_harmonised.csv
python scripts/prepare_brfss_oot.py --input data/raw/brfss_harmonised.csv
python scripts/prepare_nhanes.py --input data/raw/nhanes_harmonised.csv
```

Start `jupyter lab` from the repository root and run the desired notebook under `notebooks/`;
outputs are written under `results/` and `figures/`.

## Verification

These checks use synthetic inputs and require no survey downloads.

```powershell
python -m pytest tests/test_data_pipeline.py -q
python tests/smoke_notebooks.py
```

The tests check feature counts, subgroup boundaries, splits, and training-only imputation.
The smoke check compiles every code cell, executes only imports, configuration, and model
definitions, then runs one small CPU forward pass per notebook.

## Citation / Paper Reference

> Pengcheng Zhang and Ven Jyn Kok, “Rule-Anchored Mixture of Experts for Subgroup-Aware Diabetes and Dysglycemia Classification,” *IEEE Access*, manuscript `Access-2026-53313`.
>
> Universiti Kebangsaan Malaysia.
