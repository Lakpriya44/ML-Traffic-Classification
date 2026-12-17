# ML Traffic Classification (ISCX VPN-nonVPN 2016)

Machine learning project to classify network traffic into application types using **time-based flow features**,
and to tell apart **normal** traffic from traffic sent through a **VPN**.

Each team member trains and evaluates **one model** on the same processed data, so all models can be compared fairly.

---

## Team

| Member | Name | GitHub | Responsibility | Status |
|---|---|---|---|---|
| Member 1 | _(add name)_ | _(add handle)_ | Data inspection, cleaning and processed train/test files | Done |
| Member 2 | _(add name)_ | _(add handle)_ | Logistic Regression | Done |
| Member 3 | _(add name)_ | _(add handle)_ | XGBoost | Done |
| Member 4 | _(add name)_ | _(add handle)_ | _(add model)_ | _(add status)_ |
| Member 5 | _(add name)_ | _(add handle)_ | _(add model)_ | _(add status)_ |

> Each member: please fill in your own row and your own section below.

---

## Dataset

- **Source:** ISCX VPN-nonVPN 2016, **Scenario B** (time-based features), ARFF files in `data/raw/Scenario_B/`
- **Time windows (timeouts):** 15s, 30s, 60s, 120s
- **Tasks:**
  - `14class`: 7 traffic types x (normal / VPN), e.g. `CHAT`, `VPN-CHAT`, `VOIP`, `VPN-VOIP`
  - `7class`: the "AllinOne" files with 7 traffic types (`BROWSING`, `CHAT`, `FT`, `MAIL`, `P2P`, `STREAMING`, `VOIP`)
- **Features:** 21 time-based features that are common to all four timeouts

```
duration, min_fiat, min_biat, max_fiat, max_biat, mean_fiat, mean_biat,
flowPktsPerSecond, flowBytesPerSecond, min_flowiat, max_flowiat, mean_flowiat, std_flowiat,
min_active, mean_active, max_active, std_active, min_idle, mean_idle, max_idle, std_idle
```

### Data preparation (Member 1)

Done by `src/build_processed.py`. The original ARFF files are never changed.

1. Keep only the 21 common features (the 60s files use different `fiat`/`biat` columns, so only the shared ones are used).
2. Remove extra exact duplicate rows (same features and same label).
3. Give rows with identical features the same `group_id`.
4. Flag rows where the same features appear with more than one label (`conflict_flag = 1`). These rows are kept.
5. Make a **group-aware, stratified 80/20 train/test split** (`StratifiedGroupKFold`, seed 42),
   so identical feature vectors never appear in both train and test (`group_overlap = 0`).

Output: `data/processed/{task}_{timeout}s_train.csv` and `..._test.csv`, plus `processing_summary.csv`.

| Timeout | Task | Raw rows | After dedup | Train | Test |
|---|---|---:|---:|---:|---:|
| 15s | 14class | 18,758 | 18,074 | 14,459 | 3,615 |
| 30s | 14class | 14,651 | 13,638 | 10,910 | 2,728 |
| 60s | 14class | 15,515 | 14,729 | 11,783 | 2,946 |
| 120s | 14class | 10,782 | 9,589 | 7,671 | 1,918 |

Investigations behind these choices (negative values, `min_flowiat`, duplicates, normal vs AllinOne, schema checks)
are in `src/investigations/`, and summary reports are in `reports/` (`dataset_audit_summary.csv`, `class_distributions.csv`).

**Main data notes**

- The data is **imbalanced** (for example `MAIL` has far fewer rows than `VOIP` or `BROWSING`),
  so **macro F1** is used as the main score, together with balanced accuracy and MCC.
- Some features have `-1` values. These were investigated and kept.

---

## Project structure

```
ML-Traffic-Classification/
├── data/
│   ├── raw/Scenario_B/            original ARFF files (15s, 30s, 60s, 120s + AllinOne)
│   └── processed/                 cleaned train/test CSV files for every timeout and task
├── notebooks/
│   ├── 01_dataset_inspection.ipynb
│   ├── 02_xgboost_model.ipynb
│   ├── 06a_random_forest.ipynb
│   └── 06b_svm.ipynb
├── reports/
│   ├── class_distributions.csv
│   ├── dataset_audit_summary.csv
│   ├── figures/                   Logistic Regression confusion matrices
│   └── results/
│       ├── logreg_*.csv, logistic_regression_*.csv    Logistic Regression results
│       ├── xgboost/                XGBoost results (figures, tables, model info)
│       ├── random_forest/          tuned Random Forest results
│       └── svm/                    SVM results
├── src/
│   ├── load_data.py               shared ARFF loader
│   ├── build_processed.py         builds data/processed/
│   ├── preprocessing/             dataset audit
│   ├── investigations/            data quality checks
│   └── models/                    model scripts
├── requirements.txt
└── README.md
```

---

## Setup

```bash
pip install -r requirements.txt
```

Python 3.11 was used. To rebuild the processed data (optional, the files are already in the repo):

```bash
cd src
python build_processed.py
```

---

## Models

All models use the same processed files from `data/processed/`, the same 21 features and the same metrics,
so the results can be compared directly. The main development dataset is **14class, 15s**.

### Logistic Regression (Member 2)

- Scripts: `src/models/logistic_regression.py`, `src/models/logistic_regression_all_timeouts.py`
- Pipeline: `StandardScaler` + `LogisticRegression`, two versions: **baseline** and **balanced** (`class_weight="balanced"`)
- Run on all four timeouts (14class)
- Results: `reports/results/logistic_regression_timeout_comparison.csv`, per-run reports `reports/results/logreg_*.csv`,
  confusion matrices in `reports/figures/`

| Timeout | Version | Accuracy | Macro F1 | Balanced acc. | MCC |
|---|---|---:|---:|---:|---:|
| 15s | baseline | 0.481 | 0.295 | 0.308 | 0.414 |
| 15s | balanced | 0.431 | 0.349 | 0.407 | 0.387 |
| 30s | balanced | 0.353 | 0.324 | 0.395 | 0.316 |
| 60s | balanced | 0.362 | 0.280 | 0.320 | 0.316 |
| 120s | balanced | 0.322 | 0.285 | 0.347 | 0.267 |

_(Member 2: add your notes and conclusions here.)_

### XGBoost (Member 3)

- Notebook: `notebooks/02_xgboost_model.ipynb` (markdown explanation in every section)
- Results folder: `reports/results/xgboost/` (`figures/`, `tables/`, `model/`, `best_params.json`)
- Needs the `xgboost` package (already in `requirements.txt`). The full notebook takes about 45 minutes on a 12-core laptop.

**What the notebook does**

1. Labels encoded with `LabelEncoder` (XGBoost needs class numbers)
2. Baseline `XGBClassifier` (default settings, `tree_method="hist"`)
3. **Hyperparameter tuning** with `RandomizedSearchCV` (40 settings) using **group-aware 5-fold cross validation** (`StratifiedGroupKFold` on `group_id`), best model picked by macro F1
4. Class weight check: tuned model with and without balanced sample weights (chosen by CV)
5. Cross validation of the best model (score of every fold)
6. **Learning curves** (baseline vs tuned)
7. **Boosting curve**: train and validation log loss / error after every tree
8. **Validation curves** for `n_estimators`, `max_depth`, `learning_rate`
9. Final test on the hold-out test set (used only once)
10. Per-class report, confusion matrix, most common mistakes
11. Gain and permutation feature importance
12. Same tuned settings on all four timeouts, and comparison with Logistic Regression

**Best settings:** `n_estimators=400`, `max_depth=10`, `learning_rate=0.2`, `subsample=0.6`, `colsample_bytree=0.7`,
`min_child_weight=3`, `gamma=0`, `reg_lambda=5`, `reg_alpha=0.5`, no class weights

**Results (14class, 15s)**

| | Accuracy | Macro F1 | Balanced acc. | MCC |
|---|---:|---:|---:|---:|
| 5-fold CV (train) | 0.850 | 0.822 ± 0.008 | 0.819 | |
| Test (baseline, default settings) | 0.854 | 0.816 | 0.811 | 0.837 |
| **Test (tuned)** | **0.861** | **0.824** | **0.821** | **0.844** |

| Timeout | Accuracy | Macro F1 | MCC |
|---|---:|---:|---:|
| 15s | 0.861 | 0.824 | 0.844 |
| 30s | 0.850 | 0.814 | 0.831 |
| 60s | 0.867 | 0.823 | 0.851 |
| 120s | 0.818 | 0.773 | 0.785 |

**Key findings**

- Macro F1 is about **2.4x higher** than Logistic Regression (0.824 vs 0.349 on 15s), because the class boundaries are non-linear.
- Tuning gave a small but consistent gain over the default XGBoost (CV macro F1 0.819 → 0.822, test 0.816 → 0.824).
- Balanced class weights raised balanced accuracy a little but lowered macro F1, so they were not used.
- The model still has a train–validation gap (train macro F1 ≈ 0.98, validation ≈ 0.82), and the learning curve is still rising, so **more data would help**.
- The boosting curve shows validation log loss is lowest around 180 trees, while macro F1 keeps improving slowly up to 400 trees.
- Hardest pairs: `BROWSING` ↔ `VPN-BROWSING`, `VPN-CHAT` ↔ `VPN-FT`, `VPN-P2P` → `P2P`. Easiest classes: `VOIP`, `VPN-VOIP` (F1 ≈ 0.99).
- Most important features (permutation): `flowBytesPerSecond`, `min_flowiat`, `duration`, `max_biat`.
- Shorter windows work better; 120s is the weakest (fewest training rows).

### Random Forest (Member 3)

- Notebook: `notebooks/06a_random_forest.ipynb` (plain-English explanation above every step)
- Results: `reports/results/random_forest/` (old fixed-settings run kept in `results/random_forest/` as the baseline)
- Method: `RandomizedSearchCV` (40 settings) with group 5-fold CV on the training set, scoring macro F1;
  learning curve, validation curves (`max_depth`, `min_samples_leaf`), OOB score vs number of trees; test set used once.
- Best settings: `n_estimators=400`, `max_depth=20`, `min_samples_leaf=2`, `min_samples_split=5`, `max_features=0.5`, no class weight

| 14class, 15s | Accuracy | Balanced acc. | Macro P | Macro R | Macro F1 | Weighted F1 | MCC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Train | 0.976 | 0.961 | 0.963 | 0.961 | 0.962 | 0.976 | 0.973 |
| 5-fold group CV | 0.837 | 0.804 | 0.822 | 0.804 | 0.811 ± 0.007 | 0.837 | 0.818 |
| Test (old fixed settings) | 0.847 | 0.803 | 0.821 | 0.803 | 0.811 | 0.847 | 0.829 |
| **Test (tuned)** | **0.847** | **0.805** | **0.820** | **0.805** | **0.811** | **0.846** | **0.829** |

| Timeout (14class) | CV macro F1 | Test accuracy | Test macro F1 | Test MCC |
|---|---:|---:|---:|---:|
| 15s | 0.811 | 0.847 | 0.811 | 0.829 |
| 30s | 0.792 | 0.834 | 0.797 | 0.813 |
| 60s | 0.781 | 0.842 | 0.803 | 0.823 |
| 120s | 0.755 | 0.810 | 0.771 | 0.774 |

7class (extra): test macro F1 0.866 / 0.859 / 0.857 / 0.814 for 15 / 30 / 60 / 120s.

**Conclusions**

- Training scores near 1.0 are expected: every tree is grown deep on its own bootstrap sample. CV (0.811) and OOB (0.815) are the honest scores, and the test score (0.811) matches them.
- Tuning did not raise the test score over the old forest, but it reduced overfitting (train/CV gap 0.19 to 0.15) by limiting depth and leaf size. Too much regularization (depth ≤ 10, leaf ≥ 8) underfits.
- More than about 200 trees does not help (OOB curve is flat); balanced class weights did not improve macro F1.
- Hardest pairs: `BROWSING` ↔ `VPN-BROWSING` (121 test flows), `VPN-CHAT` ↔ `VPN-FT` (45), `VPN-BROWSING` ↔ `VPN-CHAT` (34). Top features (permutation): `flowBytesPerSecond`, `min_flowiat`, `duration`.
- The learning curve is still rising, so more data would help more than more tuning; 120s (fewest rows) is the weakest timeout.

### SVM (Member 3)

- Notebook: `notebooks/06b_svm.ipynb`
- Results: `reports/results/svm/`
- Pipeline: `log1p` (−1 codes set to 0) → `StandardScaler` → `SVC(random_state=42, cache_size=1000)`
- Method: `GridSearchCV` with group 5-fold CV, scoring macro F1, in two stages: coarse grid (linear / RBF / poly, C 0.1–1000, gamma, degree, class weight; 160 settings)
  on a stratified 30% subsample, then a refined RBF grid (C and gamma ×0.1 to ×10 around the coarse best) on the full training set.
  Validation curves for C and gamma, C × gamma heat map, learning curve; test set used once.
- Best settings: `kernel="rbf"`, `C=100`, `gamma=1`, no class weight

| 14class, 15s | Accuracy | Balanced acc. | Macro P | Macro R | Macro F1 | Weighted F1 | MCC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Train | 0.936 | 0.924 | 0.927 | 0.924 | 0.925 | 0.936 | 0.929 |
| 5-fold group CV | 0.843 | 0.823 | 0.825 | 0.823 | 0.823 ± 0.007 | 0.843 | 0.825 |
| **Test** | **0.850** | **0.822** | **0.821** | **0.822** | **0.820** | **0.849** | **0.832** |

| Kernel (full train, CV) | Train macro F1 | CV macro F1 |
|---|---:|---:|
| Linear (C=1000) | 0.602 | 0.587 |
| Polynomial (degree 3, C=1000, gamma=0.1) | 0.876 | 0.803 |
| **RBF (C=100, gamma=1)** | **0.927** | **0.823** |

| Timeout (14class) | CV macro F1 | Test accuracy | Test macro F1 | Test MCC |
|---|---:|---:|---:|---:|
| 15s | 0.823 | 0.850 | 0.820 | 0.832 |
| 30s | 0.803 | 0.843 | 0.824 | 0.823 |
| 60s | 0.777 | 0.839 | 0.801 | 0.820 |
| 120s | 0.755 | 0.799 | 0.775 | 0.762 |

Training takes about 3 s; prediction 0.32 ms per flow (6,364 support vectors = 44% of training rows).

**Conclusions**

- The class boundaries are non-linear: linear SVM 0.587 vs RBF 0.823 CV macro F1, which explains why Logistic Regression struggles.
- C and gamma control under/overfitting: small values underfit (both scores low and close), large values raise the training score while validation stops improving or drops. The tuned point has a train/CV gap of 0.10 (Random Forest 0.15).
- Test macro F1 0.820 matches CV (0.823). The SVM beats the Random Forest on every test metric and is close to XGBoost (0.824), with the most even per-class results (balanced accuracy 0.822).
- Same hardest pairs as the other models: `BROWSING` ↔ `VPN-BROWSING` (119), `VPN-CHAT` ↔ `VPN-FT` (37), `CHAT` ↔ `VPN-CHAT` (34).
- Cost: needs scaling, slower prediction than trees, and the grid search on full data is expensive (hence the 30% coarse stage).

Likely examiner questions with answers: `reports/member3_viva_questions.md`.

### _(Model name)_ (Member 4)

- Notebook / script: _(add path)_
- Results folder: _(add path)_
- Method: _(tuning, cross validation, etc.)_

| | Accuracy | Macro F1 | Balanced acc. | MCC |
|---|---:|---:|---:|---:|
| CV | | | | |
| Test | | | | |

_(Add your notes and conclusions here.)_

### _(Model name)_ (Member 5)

- Notebook / script: _(add path)_
- Results folder: _(add path)_
- Method: _(tuning, cross validation, etc.)_

| | Accuracy | Macro F1 | Balanced acc. | MCC |
|---|---:|---:|---:|---:|
| CV | | | | |
| Test | | | | |

_(Add your notes and conclusions here.)_

---

## Model comparison (14class, 15s, test set)

| Model | Member | Accuracy | Macro F1 | Balanced acc. | MCC |
|---|---|---:|---:|---:|---:|
| Logistic Regression (baseline) | Member 2 | 0.481 | 0.295 | 0.308 | 0.414 |
| Logistic Regression (balanced) | Member 2 | 0.431 | 0.349 | 0.407 | 0.387 |
| XGBoost (tuned) | Member 3 | 0.861 | 0.824 | 0.821 | 0.844 |
| Random Forest (tuned) | Member 3 | 0.847 | 0.811 | 0.805 | 0.829 |
| SVM, RBF (tuned) | Member 3 | 0.850 | 0.820 | 0.822 | 0.832 |
| _(add model)_ | Member 4 | | | | |
| _(add model)_ | Member 5 | | | | |

---

## Evaluation rules (please follow for new models)

- Use the files in `data/processed/` only. Do not re-split the data.
- Use the 21 common features and the `label` column as the target.
- Use the **training set only** for tuning and cross validation. Use `group_id` with `StratifiedGroupKFold` to avoid leakage.
- Use the **test set once**, for the final result.
- Report at least: accuracy, macro F1, balanced accuracy, MCC.
- Save results in your own folder: `reports/results/<model_name>/`.
- Work on your own branch (for example `member4-<model>`) and open a pull request into `main`.

---

## Conclusion

_(To be written by the team after all models are finished.)_
