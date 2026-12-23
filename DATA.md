# Data contract

Download the official source files from the CDC pages below and place them under `data/raw/`.

## Official sources

- **BRFSS annual data and documentation (2015, 2017, 2019, 2021)**: <https://www.cdc.gov/brfss/annual_data/annual_data.htm>
  - Primary 2015 G1 (`N = 84,145`) and G2 (`N = 143,892`) splits use the public 2015 21-predictor BRFSS health-indicators extract.
  - Unified CDC LLCP files (`LLCP2015`, `LLCP2017`, `LLCP2019`, `LLCP2021`; `2015 LLCP` G1/G2: `92,829` / `132,785`) supply cross-wave G0 and 2021 temporal harmonization.
- **NHANES continuous cycles and component files (2003--2018, cycles C--J)**: <https://wwwn.cdc.gov/nchs/nhanes/continuousnhanes/default.aspx?Cycle=2017-20>
- **NHANES continuous-data FAQ and analytic guidelines**: <https://wwwn.cdc.gov/nchs/nhanes/ContinuousNhanes/faq.aspx>

## Survey design

Primary analyses use unweighted analytic samples; survey-design variables (BRFSS `_LLCPWT`, `_STSTR`, `_PSU` and NHANES `WTMEC2YR`, `WTSAF2YR`, `SDMVSTRA`, `SDMVPSU`) are not used in the unweighted model inputs.

## Harmonized inputs

Harmonize the year-specific questionnaire codes before running the three `prepare_*.py` scripts.
Each input CSV needs the exact predictor names below, a source-period column, and a binary
`Diabetes_012_binary` column. The two surveys use different definitions of this outcome.

### BRFSS (21 predictors)

- **Source-period column**: `source_year` with values `2015`, `2017`, `2019`, and `2021`.
- **Outcome (`Diabetes_012_binary`)**: self-reported diagnosed diabetes or borderline/prediabetes. Under unified CDC LLCP extraction (`DIABETE3` in 2015/2017; `DIABETE4` in 2019/2021), CDC codes `1` (Yes) and `4` (borderline/prediabetes) are mapped to `1`, code `3` (No) is mapped to `0`, and gestational diabetes (`2`) as well as refused/missing responses (`7`, `9`) are excluded. In the public 2015 21-predictor extract used for primary 2015 G1/G2 (`84,145` / `143,892`), `Diabetes_012 >= 1` maps to `1` and gestational-only maps to `0`.
- **Key cross-year CDC source columns (2017 / 2019 / 2021)**
  - `HighBP`: `_RFHYPE5` (2017, 2019) / `_RFHYPE6` (2021)
  - `HighChol`: `_RFCHOL1` (2017) / `_RFCHOL2` (2019) / `_RFCHOL3` (2021)
  - `CholCheck`: `_CHOLCH1` (2017) / `_CHOLCH2` (2019) / `_CHOLCH3` (2021)
  - `HvyAlcoholConsump`: `_RFDRHV5` (2017) / `_RFDRHV7` (2019, 2021)
  - `AnyHealthcare`: `HLTHPLN1` (2017, 2019) / `_HLTHPLN` (2021)
  - `NoDocbcCost`: `MEDCOST` (2017, 2019) / `MEDCOST1` (2021)
  - `Sex`: `SEX` (2017) / `SEXVAR` (2019, 2021)
  - `Income`: `INCOME2` (1--8 in 2017, 2019) / `INCOME3` (1--11 in 2021, with codes 9--11 collapsed into top bracket 8 to match the 2015/2017/2019 top category)
  - `BMI` comes from `_BMI5 / 100.0` and `Age` from `_AGEG5YR` (13 ordinal bands).
- **Features (21)**:

`HighBP, HighChol, CholCheck, Smoker, Stroke, HeartDiseaseorAttack, PhysActivity, Fruits, Veggies,
HvyAlcoholConsump, AnyHealthcare, NoDocbcCost, DiffWalk, Sex, Age, GenHlth, Education, Income, BMI,
MentHlth, PhysHlth`.

### NHANES (27 predictors)

- **Source-period column**: `source_cycle`, encoded either as `C`--`J` or as `YYYY-YYYY` (`2003-2004` through `2017-2018`).
- **Composite dysglycemia (`Diabetes_012_binary`)** is positive if any of the following holds.
  - The participant reports a diabetes diagnosis or diabetes medication use (`DIQ010`, `DIQ050`, or the cycle-specific `DIQ070`/`DID070` equals `1`).
  - Fasting plasma glucose (`LBXGLU`) is at least 110 mg/dL.
  - Glycated hemoglobin (`LBXGH`) is at least 6.0%.
- **Outcome verification.** The manuscript reports that programmatic reconstruction from the raw NHANES component files matched every saved analytic-cohort label (41,034/41,034). The preparation script takes the labels as input. The predictors exclude the outcome components and HOMA-IR.
- **Family history of diabetes** is stored in the column `FamHx_T2D`. The source items (`MCQ250A` or `MCQ300C`) cover diabetes of any type. Code a reported family history as `1` and a negative, refused, unknown, or unasked response as `0`.
- **Derived ratios.** Compute `SugarDensity` and `TG_HDL_ratio` from valid raw values during harmonization. Leave each ratio missing if its inputs are invalid or unavailable. Each ratio gets its own training median, independently of the medians for its components.
- **Features (27)**:

`Sex, HighBP, FamHx_T2D, Smoker, HvyAlcoholConsump, PhysActivity, Age, Race, GenHlth, BMI, SBP, DBP,
IncomePovertyRatio, DietEnergy, DietCarb, DietFat, DietSugar, HDL, non_HDL, ALT, GGT, UricAcid,
PulsePressure, SugarDensity, FastingInsulin, Triglyceride, TG_HDL_ratio`.

### Subgroup rule and preprocessing

`Age` uses 13 ordinal bands. The same band boundary corresponds to different ages in the two surveys.

| Clinical subgroup | Rule | BRFSS age | NHANES age |
| --- | --- | --- | --- |
| G0 (young-lean) | BMI < 27, bands 1–5 | <45 years (18–44) | <43 years (code 5 covers 38–42) |
| G1 (older-lean) | BMI < 27, bands 6–13 | ≥45 years | ≥43 years |
| G2 (higher BMI) | BMI ≥ 27 | All ages | All ages |

The scripts drop rows missing the target, `Age`, or `BMI`, assign subgroups, and create the
[study splits](README.md#study-splits). For each predictor, BRFSS main uses the subgroup's training
median. BRFSS temporal and NHANES use the median pooled across all three training subgroups.
The notebooks fit continuous-feature scaling on training data only.

NHANES retains participants with missing `FastingInsulin` in every subgroup, including G0.
`prepare_nhanes.py` treats `LBXIN` values outside **0.5–400 μU/mL** as missing and keeps both
endpoints. It fills missing and out-of-range values in all splits with the median of valid training
observations. The manuscript reports nine out-of-range measurements and imputation for 52.9% of
the G0 test set.
