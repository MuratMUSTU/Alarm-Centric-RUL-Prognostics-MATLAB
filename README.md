# Decision-Oriented Prognostics of Aircraft Turbofan Engines (MATLAB Implementation)

This repository provides the MATLAB implementation accompanying the study:

> **Decision-Oriented Prognostics of Aircraft Turbofan Engines: From Failure-Proximity Learning to Engine-Level Alarm Decisions**

Rather than treating prognostics exclusively as continuous remaining useful life (RUL) estimation, the framework represents engine health by three failure-proximity states (**normal**, **warning**, and **alarm**) and explicitly separates three functional stages:

1. **Failure-proximity learning**: cost-sensitive multi-state classification.
2. **Probability-based decision calibration**: constrained, validation-based probability thresholds for the alarm and warning states.
3. **Cycle-to-engine decision integration**: a transparent, parameter-free worst-case aggregation rule. An engine is classified as an alarm engine if at least one of its cycles is predicted to be in the alarm state.

The same worst-case aggregation rule is applied to the proposed classifier and to all regression baselines, so that differences in engine-level performance can be attributed to the predictive formulation rather than to model-specific post-processing.

Experiments use the publicly available NASA C-MAPSS FD001 and FD002 datasets. FD001 is used for model development and evaluation. FD002 is used to examine cross-condition robustness under alternative predictor-set strategies.

---

## 1. Repository Contents

### 1.1 Main scripts (in code file)

| File | Purpose |
|---|---|
| `MUSTU1r_FD001_Class3.m` | **FD001 data preparation and Stage I model screening.** Data loading, failure-proximity labels (RUL < 13 / < 38 cycles), engine-level 80/20 train–validation partition, causal smoothing, feature engineering (57 candidate predictors incl. a PCA-based health index), normalization, mRMR ranking and top-20 predictor selection, Classification Learner screening of 33 models, and external validation on the 20 held-out validation engines. |
| `MUSTU2r_FD001_Class3.m` | **FD001 Stage II: decision-oriented optimization and final evaluation** of the five Stage I candidates (Ensemble Bagged Trees, Ensemble Boosted Trees, RUSBoosted Trees, Bilayered NN, Trilayered NN). Steps 4A–4E: Bayesian hyperparameter optimization with engine-grouped 5-fold CV and the alarm-F1 objective. Steps 5A–5E: final model training and cost-matrix re-selection on the validation engines. Steps 6A/6B: alarm and warning probability-threshold calibration on the validation engines. Step 7: independent test evaluation. Step 8: engine-level worst-case aggregation. |
| `MUSTU3r_FD001_Regression_Comparison.m` | Random Forest (RF) regression baseline. |
| `MUSTU4r_FD001_Weighted_RF_Regression_Comparison.m` | Low-RUL-weighted RF regression baseline. The weighting scheme (alarm–warning–normal) is selected from six candidates using pseudo-truncated validation trajectories only; the selected scheme is 5–2–1. |
| `MUSTU5r_FD001_DL_LSTM.m` | LSTM regression baseline (single network, fixed seed). |
| `MUSTU6r_FD001_DL_CNN.m` | 1-D CNN regression baseline (single network, fixed seed). |
| `MUSTU7r_FD002_Class3.m` | **FD002 cross-condition robustness experiments.** FD002-specific regime-aware preprocessing and normalization, the three predictor-set strategies (Steps 11A/11B/11C), Stage II development (Steps 12–14), test evaluation (Step 15), and engine-level worst-case aggregation (Step 16). |

### 1.2 Helper functions (in code file)

| File | Purpose |
|---|---|
| `alarmF1Loss.m` | Alarm-class objective, `1 − F1_alarm`, used in Bayesian optimization and model evaluation. |
| `initialPoints.m` | Initial points for `bayesopt`: the Stage I (Classification Learner) preset followed by seeded random points. |
| `trainClassifier.m` | Training function exported from Classification Learner, used for external retraining and validation in Stage I. |

### 1.3 Feature-selection files (in data file)

| File | Content |
|---|---|
| `selectedFeatures1.mat` | Top-20 predictors selected by mRMR on the FD001 training engines. |
| `selectedFeatures2.mat` | Top-20 predictors selected by mRMR on the FD002 training engines (domain-adapted strategy). |
| `selectedFeatures3.mat` | Common top-20 predictors, ranked by the mean of the mRMR scores computed separately on the FD001 and FD002 training data (common-feature strategy). |

mRMR ranking uses the three-state failure-proximity label as the target variable and is computed on training engines only.

### 1.4 Processed data files (in data file)

These files contain processed C-MAPSS data. They allow each script to be run from its loading step without repeating the earlier preprocessing steps.

| File | Content | Produced by |
|---|---|---|
| `TrainData1.mat` | FD001 raw data with labels and the engine-level train/validation/test partition | `MUSTU1r`, Step 4 |
| `TrainData1sfn.mat` | FD001 smoothed, feature-engineered, and normalized data with all 57 candidate predictors | `MUSTU1r`, Step 10 |
| `TrainData1sfnr.mat` | FD001 data with the selected 20 predictors | `MUSTU1r`, Step 12 |
| `TrainData2.mat` | FD002 raw data with labels and the engine-level partition | `MUSTU7r`, Step 4 |
| `TrainData2sfn.mat` | FD002 preprocessed data with all 57 candidate predictors | `MUSTU7r`, Step 10 |
| `TrainData2sfnr2.mat` | FD002 data with the FD002 mRMR top 20 (domain-adapted strategy) | `MUSTU7r`, Step 11B |
| `TrainData2sfnr3.mat` | FD002 data with the common top 20 (common-feature strategy) | `MUSTU7r`, Step 11C |
| `20_FD001_ClassificationLearnerSession.mat` | Classification Learner session of the Stage I screening | `MUSTU1r`, Step 13 |

For the fixed-feature strategy (Step 11A), the FD002 dataset is created directly from `TrainData2sfn.mat`. No separate file is needed.

---

## 2. Requirements

- MATLAB R2024a or later
- Statistics and Machine Learning Toolbox
- Predictive Maintenance Toolbox
- Deep Learning Toolbox (only for `MUSTU5r` and `MUSTU6r`)

No third-party software is required.

---

## 3. Data Preparation

The C-MAPSS data are **not** redistributed in this repository. Download them from the official NASA Prognostics Data Repository and convert `train_FD00x.txt`, `test_FD00x.txt`, and `RUL_FD00x.txt` to CSV files with the column names used in the scripts (`Engine_ID`, `Time`, operating settings, and sensor names).

**Before running, update the file paths** in the `readtable` calls:
- `MUSTU1r_FD001_Class3.m`: Step 1 (training and test data) and Step 3 (RUL file).
- `MUSTU7r_FD002_Class3.m`: Step 1 (training and test data) and Step 3 (RUL file).

Intermediate datasets are passed between scripts as `.mat` files. The corresponding `save` lines are commented out in the scripts. Uncomment them on the first run, or save the listed variables manually:

| Produced by | File | Used by |
|---|---|---|
| `MUSTU1r`, Step 10 | `TrainData1sfn.mat` (all 57 candidate predictors) | `MUSTU7r`, Step 11C |
| `MUSTU1r`, Step 12 | `TrainData1sfnr.mat` (selected 20 predictors) | `MUSTU1r` Step 13, `MUSTU2r`–`MUSTU6r` |
| `MUSTU7r`, Step 10 | `TrainData2sfn.mat` | `MUSTU7r`, Steps 11A–11C |
| `MUSTU7r`, Steps 11A / 11B / 11C | `TrainData2sfnr.mat` / `TrainData2sfnr2.mat` / `TrainData2sfnr3.mat` | `MUSTU7r`, Step 12 |

---

## 4. Execution Workflow

The scripts are organized in numbered sections (`%%`) and are intended to be run **section by section**.

### 4.1 FD001: proposed framework
1. **`MUSTU1r_FD001_Class3.m`, Steps 1–12.** Data preparation, labels, partitioning, preprocessing, feature engineering, mRMR selection. Saves `TrainData1sfnr.mat`.
2. **`MUSTU1r_FD001_Class3.m`, Steps 13–15.** Stage I screening in Classification Learner (33 models, cost-sensitive learning). Export the training function, add `rng(1,"twister")` inside it, save it as `trainClassifier.m`, and evaluate each model on the validation engines. The five candidates with the highest validation alarm F1-score are retained.
3. **`MUSTU2r_FD001_Class3.m`.** For each candidate, run its Step 4 (Bayesian optimization) and Step 5 (final model and cost-matrix re-selection). Then run Steps 6A and 6B (threshold calibration), Step 7 (test evaluation), and Step 8 (engine-level evaluation). The selected final model is the **Ensemble Bagged Trees** classifier.

### 4.2 FD001: regression baselines
Each script loads `TrainData1sfnr.mat` and runs independently:
- `MUSTU3r_FD001_Regression_Comparison.m`
- `MUSTU4r_FD001_Weighted_RF_Regression_Comparison.m`
- `MUSTU5r_FD001_DL_LSTM.m`
- `MUSTU6r_FD001_DL_CNN.m`

Continuous RUL predictions are converted into cycle-level alarm states using the same RUL < 13-cycle boundary and then aggregated with the same worst-case rule. RMSE and MAE are computed at the last observed cycle of each test engine with RUL capped at 125 cycles.

### 4.3 FD002: cross-condition robustness
Run `MUSTU7r_FD002_Class3.m`, Steps 1–10. Then run **one** of the following strategies, followed by Steps 12–16:

| Strategy | Step | Predictors | Hyperparameters, cost matrix, thresholds |
|---|---|---|---|
| Fixed-feature | 11A | FD001 top 20 | FD001 values retained |
| Domain-adapted | 11B | FD002 mRMR top 20 | Re-optimized on FD002 (BO on training engines; cost matrix and thresholds on validation engines) |
| Common-feature | 11C | Common top 20 (mean of FD001 and FD002 mRMR scores) | FD001 values retained |

In Step 12, load the dataset that corresponds to the chosen strategy.

FD002 preprocessing and normalization (six operating regimes identified by K-means on the training operating settings, regime-wise normalization, and causal smoothing) are derived from FD002 training data and are identical across the three strategies. FD002 is therefore a controlled cross-condition robustness experiment within C-MAPSS, not zero-shot transfer or external validation.

---

## 5. Key Settings

| Item | Value |
|---|---|
| Failure-proximity states | Alarm: RUL < 13; Warning: 13 ≤ RUL < 38; Normal: RUL ≥ 38 cycles |
| Data partition | 80 development / 20 validation engines (engine-level split); official test set used only for final evaluation |
| Candidate predictors | 57 (incl. PCA-based health index); top 20 selected by mRMR |
| Smoothing | Causal moving average with a [4, 0] window |
| Bayesian optimization | 50 evaluations, expected-improvement-plus, engine-grouped 5-fold CV, objective `1 − F1_alarm` |
| Final FD001 model | Ensemble Bagged Trees, cost matrix `[0 9 10; 8 0 1; 9 1 0]` |
| Threshold calibration | Validation engines only. Alarm threshold: maximizes validation alarm F1 subject to recall ≥ precision and precision ≥ 0.70 (quantile grid 0.50–0.999). Warning threshold: maximizes validation warning F1 with the alarm decisions fixed, subject to alarm recall ≥ 0.80 and alarm precision ≥ 0.70 (quantile grid 0.30–0.95). |
| Engine-level rule | Worst-case (any-alarm) aggregation, identical for all models |

---

## 6. Reproducibility Notes

- All partitions are made at the engine level, so observations from the same engine never appear in more than one subset or CV fold.
- Feature selection, hyperparameter optimization, cost-matrix re-selection, and threshold calibration use training and validation engines only. The independent test set is used only for final evaluation.
- Random seeds are fixed with `rng(...,"twister")`, and computation is restricted to a single thread (`maxNumCompThreads(1)`) for reproducibility.
- Because Stage I screening is performed interactively in Classification Learner, follow Steps 13–15 of `MUSTU1r` when reproducing that stage.
- Results may differ slightly across MATLAB versions and hardware.

---

## 7. Outputs

The scripts report:
- cycle-level alarm precision, recall, and F1-score, plus confusion matrices;
- engine-level alarm recall, precision, and F1-score;
- IDs of detected, missed, and false-alarm engines;
- validation alarm F1-scores of the development steps (BO, cost-matrix re-selection, threshold calibration);
- RMSE and MAE of the regression baselines;
- FD002 results for the three predictor-set strategies.

---

## 8. Datasets

| Subset | Training / test engines | Operating conditions | Fault modes |
|---|---|---|---|
| FD001 | 100 / 100 | 1 | 1 |
| FD002 | 260 / 259 | 6 | 1 |

Source: NASA Prognostics Center of Excellence Data Set Repository (C-MAPSS turbofan engine degradation simulation data). The datasets remain subject to their original terms of use.

---

## 9. License

This repository is intended for academic and research purposes only.

---

## 10. Citation

If you use this repository or the associated methodology, please cite:

MUSTU, M., ARAS, F., & INAL, M. *Decision-Oriented Prognostics of Aircraft Turbofan Engines: From Failure-Proximity Learning to Engine-Level Alarm Decisions.* Manuscript submitted for publication.

A DOI and the full citation will be added upon publication.

---

## 11. Contact

Murat MUSTU, Kocaeli University, Türkiye
E-mail: 226164002@kocaeli.edu.tr
ORCID: 0000-0003-1246-0074

# 13. Contact
For questions, collaborations, or research inquiries:
Murat MUSTU
Kocaeli University, Türkiye
Email: [226164002@kocaeli.edu.tr]
ORCID: 0000-0003-1246-0074
