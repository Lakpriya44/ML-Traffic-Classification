# ML Traffic Classification (ISCX VPN-nonVPN 2016)

Machine learning project to classify network traffic into application types using **time-based flow features**,
and to tell apart **normal** traffic from traffic sent through a **VPN**.

Four team members built the models on the same processed data, features, split and metrics, so all models can be compared fairly.

---

## Team

| Member | Name | GitHub | Responsibility | Status |
|---|---|---|---|---|
| Member 1 | Denuwan Lakpriya | [@Lakpriya44](https://github.com/Lakpriya44) | Data inspection, cleaning and processed train/test files | Done |
| Member 2 | Chandima Wanasinghe | [@eg20235941](https://github.com/eg20235941) | Logistic Regression + ANN (MLP) | Done |
| Member 3 | Heshan Warnasiri | [@Heshan16789](https://github.com/Heshan16789) | Random Forest, SVM | Done |
| Member 4 | Sunera Nilwakke | [@SsBucci](https://github.com/SsBucci) | XGBoost, Decision Tree | Done |

---

## Dataset

- **Source:** ISCX VPN-nonVPN 2016, **Scenario B** (time-based features), ARFF files in `data/raw/Scenario_B/`
- **Time windows (timeouts):** 15s, 30s, 60s, 120s
- **Tasks:**
  - `14class`: 7 traffic types x (normal / VPN), e.g. `CHAT`, `VPN-CHAT`, `VOIP`, `VPN-VOIP`
  - `7class`: 7 traffic types (`BROWSING`, `CHAT`, `FT`, `MAIL`, `P2P`, `STREAMING`, `VOIP`), made from the 14class files
    by removing `VPN-` from the label (this gives exactly the labels of the "AllinOne" files)
- **Features:** all 23 time-based features, the same in every file

```
duration, min_fiat, min_biat, max_fiat, max_biat, mean_fiat, mean_biat, std_fiat, std_biat,
flowPktsPerSecond, flowBytesPerSecond, min_flowiat, max_flowiat, mean_flowiat, std_flowiat,
min_active, mean_active, max_active, std_active, min_idle, mean_idle, max_idle, std_idle
```

### Important: wrong column names in the 15s, 30s and 120s ARFF files

The headers of the 15s, 30s and 120s files (normal and AllinOne) name the `fiat`/`biat` columns wrongly. The values in
all 8 files follow the 60s order; only the header text differs:

| Position | Header in 15s / 30s / 120s files | Real content (= 60s header) |
|---:|---|---|
| 1, 2 | `total_fiat`, `total_biat` | `min_fiat`, `min_biat` |
| 3, 4 | `min_fiat`, `min_biat` | `max_fiat`, `max_biat` |
| 5, 6 | `max_fiat`, `max_biat` | `mean_fiat`, `mean_biat` |
| 7, 8 | `mean_fiat`, `mean_biat` | `std_fiat`, `std_biat` |

Evidence: with the header names, `min <= mean <= max` holds for **0%** of rows in the 15s, 30s and 120s files. With the
60s names it holds for 87-95% of rows, and for 100% once the rounding of the stored mean is allowed for; `max_fiat <= duration`
holds for 100% of rows. `src/load_data.py` renames these columns by position when it loads the files.
The full check is in `notebooks/01_dataset_inspection.ipynb` and `data/README.md`.

An earlier version of this project kept only the 21 names that appear in both headers. Because of the shift, the 15/30/120s
files and the 60s files then held different physical features, and some feature-importance names were wrong.
All processed data and every model below were rebuilt with the 23 correct features (see [Corrections](#corrections)).

### Data preparation (Member 1: Denuwan Lakpriya)

Done by `src/build_processed.py`. The original ARFF files are never changed.

1. Load each file with `load_arff()`, which fixes the column names (above), and keep all 23 features.
2. 14class: remove extra exact duplicate rows (same features and same label).
3. Give rows with identical features the same `group_id`.
4. Flag rows where the same features appear with more than one label (`conflict_flag = 1`). These rows are kept.
5. Make a **group-aware, stratified 80/20 train/test split** (`StratifiedGroupKFold`, seed 42),
   so identical feature vectors never appear in both train and test (`group_overlap = 0`).
6. 7class: take the 14class train and test files and remove `VPN-` from the label. The 7class files have exactly the
   same rows (same order) and the same test set as the 14class files, so the two tasks can be compared and combined.
   The script checks row by row that this gives the AllinOne files' labels and features.

Output: `data/processed/{task}_{timeout}s_train.csv` and `..._test.csv`, plus `processing_summary.csv`.
Details and column descriptions: `data/README.md`.

| Timeout | Raw rows | After dedup | Train | Test | Conflict rows (14class) |
|---|---:|---:|---:|---:|---:|
| 15s | 18,758 | 18,074 | 14,459 | 3,615 | 100 |
| 30s | 14,651 | 13,638 | 10,910 | 2,728 | 83 |
| 60s | 15,515 | 14,729 | 11,783 | 2,946 | 174 |
| 120s | 10,782 | 9,589 | 7,671 | 1,918 | 173 |

The 7class files have the same row counts.

Investigations behind these choices (negative values, `min_flowiat`, duplicates, normal vs AllinOne, schema checks)
are in `src/investigations/` and `notebooks/01_dataset_inspection.ipynb`. Summary reports are in `reports/`
(`dataset_audit_summary.csv`, `class_distributions.csv`, made by `src/preprocessing/01_audit_datasets.py`).

**Main data notes**

- The data is **imbalanced** (for example `MAIL` has far fewer rows than `VOIP` or `BROWSING`),
  so **macro F1** is used as the main score, together with balanced accuracy and MCC.
- Many features use `-1` as a "not available" code (about 60% of rows for the `active`/`idle` min/max features at 15s).
  These values are kept.
- `min_flowiat` has values below -1 (as low as -1,247), which are impossible for a time gap: 127, 102, 92 and 84 raw rows
  at 15s, 30s, 60s and 120s. They are kept unchanged; trees are not affected, and the `log1p` step used by Logistic
  Regression, the MLP and the SVM clips negative values to 0.
- **Limitation:** the split keeps only **identical** feature vectors together. Flows from the same capture session can be
  very similar without being identical, and the files have no session ID, so all test scores are probably slightly optimistic.

---

## Project structure

```
ML-Traffic-Classification/
├── .github/workflows/
│   └── protect-main.yml           keyword check and main-branch guard (see "Branch protection checks")
├── data/
│   ├── README.md                  data description, column-name fix, processing steps
│   ├── raw/Scenario_B/            original ARFF files (15s, 30s, 60s, 120s + AllinOne)
│   └── processed/                 train/test CSV files for every timeout and task (23 features)
├── notebooks/
│   ├── 01_dataset_inspection.ipynb   raw data checks and the column-name evidence (Member 1)
│   ├── 02_xgboost_model.ipynb        XGBoost (Member 4)
│   ├── 02_decision_tree_model.ipynb  Decision Tree (Member 4)
│   ├── 04a_logistic_regression.ipynb Logistic Regression (Member 2)
│   ├── 04b_ann_mlp.ipynb             ANN / MLP (Member 2)
│   ├── 06a_random_forest.ipynb       Random Forest (Member 3)
│   └── 06b_svm.ipynb                 SVM (Member 3)
├── reports/
│   ├── class_distributions.csv
│   ├── dataset_audit_summary.csv
│   └── results/                   one folder per model
│       ├── logistic_regression/   tuned LR; first_version/ = first untuned scripts
│       ├── ann_mlp/
│       ├── xgboost/               figures/, tables/, model/
│       ├── decision_tree/         figures/, tables/, model/, tree_rules.txt
│       ├── random_forest/         tuned RF; first_version/ = first fixed-settings script
│       └── svm/
├── src/
│   ├── load_data.py               shared ARFF loader (fixes the column names)
│   ├── build_processed.py         builds data/processed/
│   ├── common/evaluation.py       shared metrics, CV splitter and plots
│   ├── preprocessing/             dataset audit
│   ├── investigations/            data quality checks
│   ├── inspect_dataset.py, analyze_class_distribution.py, diagnose_arff.py,
│   │   duplicate_policy_check.py, test_60s_in_memory.py   early inspection and check scripts (Member 1)
│   └── models/                    model scripts and helpers
├── scripts/
│   ├── check_no_ai_mentions.sh    keyword check used by the workflow and the hook
│   └── hooks/pre-push             optional local pre-push hook
├── requirements.txt
└── README.md
```

Saved model files (`*.joblib`) are not committed (see `.gitignore`); each notebook or script writes them into a
`model/` subfolder of its results folder when it runs.

---

## Setup

```bash
pip install -r requirements.txt
```

All results were produced with Python 3.13 and the exact package versions in `requirements.txt`
(scikit-learn 1.9.1, xgboost 3.2.0), except the Decision Tree: Python 3.11, scikit-learn 1.9.1, numpy 2.4.6,
pandas 3.1.1. scikit-learn must stay below 1.10, because 1.10 removed the `penalty`
argument of `LogisticRegression` used in notebook 04a.

To rebuild the processed data (optional, the files are already in the repo):

```bash
cd src
python build_processed.py
```

To reproduce every result, run the first-version scripts from `src/models/` (`logistic_regression.py`,
`logistic_regression_all_timeouts.py`, `random_forest.py`), then the notebooks from the `notebooks/` folder in this order
(some notebooks read results of earlier ones): `01`, `04a`, `04b`, `02_xgboost_model`, `06a`, `06b`, `02_decision_tree_model` (last, because it compares with every other model). On a 4-core machine the model
notebooks take about 20 to 35 minutes each (the Decision Tree only a few minutes).

---

## Models

All models use the same processed files from `data/processed/`, the same 23 features and the same metrics,
so the results can be compared directly. The main development dataset is **14class, 15s**.

### Logistic Regression (Member 2: Chandima Wanasinghe)

- Notebook: `notebooks/04a_logistic_regression.ipynb` (plain-English explanation above every step)
- Results folder: `reports/results/logistic_regression/` (metrics summary, per-class report, confusion matrices,
  tuning results and heat map, learning curve, validation curve over `C`, polynomial experiment, timeouts)
- Shared helpers: `src/common/evaluation.py` (team module) and `src/models/member2_utils.py`
  (log1p step, CV with every metric, most confused pairs)
- Pipeline: `log1p` (negative `-1` codes clipped to 0 first) → `StandardScaler` → `LogisticRegression(max_iter=5000)`
- Tuning: `GridSearchCV` with `StratifiedGroupKFold` (5 folds, `group_id`), macro F1, over `C` (0.001 to 100),
  penalty `l2` / `l1` / `elasticnet` and `class_weight` `None` / `balanced` (36 settings)
- **Best settings:** L1, `C=10`, no class weights (L1, L2 and elastic-net are within 0.001 of each other)
- First version (kept for reference): `src/models/logistic_regression*.py` (StandardScaler only, no tuning),
  results in `reports/results/logistic_regression/first_version/`

| (14class, 15s) | Accuracy | Balanced acc. | Macro F1 | Weighted F1 | MCC |
|---|---:|---:|---:|---:|---:|
| First version (scaler only, balanced, untuned), test | 0.431 | 0.403 | 0.348 | | 0.387 |
| Train | 0.652 | 0.579 | 0.593 | 0.645 | 0.610 |
| 5-fold group CV | 0.646 | 0.570 | 0.583 ± 0.008 | 0.638 | 0.604 |
| **Test (tuned)** | **0.659** | **0.579** | **0.593** | **0.652** | **0.619** |

| Timeout | CV macro F1 | Test accuracy | Test macro F1 | Test MCC |
|---|---:|---:|---:|---:|
| 15s | 0.583 | 0.659 | 0.593 | 0.619 |
| 30s | 0.530 | 0.609 | 0.531 | 0.557 |
| 60s | 0.481 | 0.559 | 0.486 | 0.504 |
| 120s | 0.506 | 0.570 | 0.517 | 0.491 |

**Key findings**

- `log1p` before scaling was the key fix: CV macro F1 went from 0.297 to 0.567 before tuning. The features are very skewed
  (up to about 6e8), and a few huge values dominated the old model. Tuning added about 0.02.
- The model **underfits (high bias)**: train, CV and test macro F1 are all about 0.58 to 0.59, the learning curve lines are low
  and touching (gap 0.011), and the validation curve over `C` never turns down. More data or weaker regularization will not help.
- **Non-linearity helps:** adding degree-2 polynomial features raises CV macro F1 to 0.742 (+0.16). This motivates the ANN.
- Accuracy (0.66) is above macro F1 (0.59) because big classes (VOIP, P2P) are easy and small or look-alike classes
  (MAIL, CHAT, VPN-P2P, VPN-CHAT) are weak. `class_weight="balanced"` raised recall on small classes but lowered macro F1 by about 0.02.
- Most confused pairs: BROWSING ↔ VPN-BROWSING, VOIP ↔ VPN-VOIP, VPN-CHAT ↔ VPN-FT. 15s is the best timeout.

### ANN, MLP (Member 2: Chandima Wanasinghe)

- Notebook: `notebooks/04b_ann_mlp.ipynb` (plain-English explanation above and below every step)
- Results folder: `reports/results/ann_mlp/` (metrics summary, per-class report, confusion matrices, tuning results,
  epoch curves, overfitting demo, learning curve, validation curves for `alpha` and network size, timeouts, LR vs MLP)
- Pipeline: `log1p` → `StandardScaler` → `MLPClassifier(early_stopping=True, validation_fraction=0.1, n_iter_no_change=20, max_iter=500)`
- Tuning: `RandomizedSearchCV` (30 settings) with the same group CV and macro F1, over `hidden_layer_sizes`, `alpha` (1e-5 to 1e-1),
  `learning_rate_init` (1e-4 to 1e-2), `activation` (relu / tanh) and `batch_size` (64 / 128 / 256)
- **Best settings:** `hidden_layer_sizes=(256, 128, 64)`, `activation="tanh"`, `alpha=0.0023`, `learning_rate_init=0.0016`, `batch_size=256`

| (14class, 15s) | Accuracy | Balanced acc. | Macro F1 | Weighted F1 | MCC |
|---|---:|---:|---:|---:|---:|
| Train | 0.919 | 0.891 | 0.895 | 0.919 | 0.910 |
| 5-fold group CV | 0.862 | 0.829 | 0.829 ± 0.011 | 0.861 | 0.846 |
| **Test (tuned)** | **0.863** | **0.821** | **0.827** | **0.862** | **0.847** |

| Timeout | CV macro F1 | Test accuracy | Test macro F1 | Test MCC |
|---|---:|---:|---:|---:|
| 15s | 0.829 | 0.863 | 0.827 | 0.847 |
| 30s | 0.804 | 0.858 | 0.824 | 0.840 |
| 60s | 0.766 | 0.834 | 0.784 | 0.814 |
| 120s | 0.751 | 0.779 | 0.738 | 0.739 |

**Key findings**

- **Why the ANN beats Logistic Regression with 14 classes:** hidden layers with non-linear activations learn curved class
  boundaries. Test macro F1 rises from 0.593 to **0.827** and every class improves, most of all CHAT (+0.37), MAIL (+0.37)
  and FT (+0.26).
- **Overfitting is moderate and controlled:** train 0.895 vs test 0.827 (gap 0.068, much smaller than XGBoost's). Early stopping keeps
  the best epoch (epoch 71 of 92). Very large `alpha` (1 or 10) underfits. A bigger unregularized network (512, 256, 128) scores about
  0.01 higher in CV (within one standard deviation) with a bigger gap (0.080 vs 0.073).
- The learning curve is still rising (validation 0.54 → 0.835), so more data would help.
- Accuracy (0.863) and macro F1 (0.827) are close and MCC is 0.847, so the score is not driven only by the big classes.
- Most confused pairs: BROWSING ↔ VPN-BROWSING, VPN-BROWSING ↔ VPN-CHAT, VPN-CHAT ↔ VPN-FT. 15s is the best timeout, 120s the weakest.

### XGBoost (Member 4: Sunera Nilwakke)

- Notebook: `notebooks/02_xgboost_model.ipynb` (markdown explanation in every section)
- Results folder: `reports/results/xgboost/` (`figures/`, `tables/`, `model/`, `best_params.json`)
- Needs the `xgboost` package (in `requirements.txt`).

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
11. Gain importance, and permutation importance measured on the **training CV folds** (the test set is not used for it)
12. The 15s settings on all four timeouts, and comparison with Logistic Regression

**Best settings:** `n_estimators=300`, `max_depth=10`, `learning_rate=0.05`, `subsample=0.6`, `colsample_bytree=0.5`,
`min_child_weight=1`, `gamma=0.1`, `reg_lambda=1`, `reg_alpha=0.1`, no class weights

**Results (14class, 15s)**

| | Accuracy | Macro F1 | Balanced acc. | MCC |
|---|---:|---:|---:|---:|
| 5-fold CV (train) | 0.878 | 0.847 ± 0.005 | 0.841 | |
| Test (baseline, default settings) | 0.876 | 0.837 | 0.830 | 0.862 |
| **Test (tuned)** | **0.881** | **0.846** | **0.840** | **0.867** |

The settings were tuned on 15s only and **reused** for the other timeouts (not re-tuned), so the 30s, 60s and 120s rows
show how the 15s settings transfer:

| Timeout | Accuracy | Macro F1 | MCC |
|---|---:|---:|---:|
| 15s | 0.881 | 0.846 | 0.867 |
| 30s | 0.873 | 0.835 | 0.857 |
| 60s | 0.864 | 0.822 | 0.848 |
| 120s | 0.842 | 0.806 | 0.813 |

**Key findings**

- XGBoost has the best test scores of all models. Its macro F1 (0.846) is about 0.25 higher than the tuned Logistic Regression
  (0.593), because the class boundaries are non-linear (the untuned first LR version reached only 0.348).
- Tuning gave a small but consistent gain over the default XGBoost (CV macro F1 0.844 → 0.847, test 0.837 → 0.846).
- Balanced class weights raised balanced accuracy a little but lowered macro F1, so they were not used.
- The model has a clear train–validation gap (train macro F1 ≈ 0.975, validation ≈ 0.847), and the learning curve is still rising, so **more data would help**.
- Validation log loss keeps falling slowly up to the 300th tree (learning rate 0.05).
- Hardest pairs: `BROWSING` ↔ `VPN-BROWSING`, `VPN-CHAT` ↔ `VPN-FT`, `VPN-BROWSING` ↔ `VPN-CHAT`. Easiest classes: `VOIP`, `VPN-VOIP` (F1 ≈ 0.99).
- Most important features (permutation, training CV folds): `flowBytesPerSecond`, `min_flowiat`, `min_fiat`, `min_biat`, `duration`.
  `min_fiat` and `min_biat` were missing from the earlier 21-feature files.
- Shorter windows work better; 120s is the weakest (fewest training rows).

### Decision Tree (Member 4: Sunera Nilwakke)

- Notebook: `notebooks/02_decision_tree_model.ipynb` (markdown explanation in every section)
- Results folder: `reports/results/decision_tree/` (`figures/`, `tables/`, `model/`, `best_params.json`, `tree_rules.txt`)
- Uses all 23 numerical features, with no scaling (trees do not need it)
- Tuning: `RandomizedSearchCV` (150 settings) with group-aware 5-fold CV, macro F1; learning curves and validation curves
  (`max_depth`, `min_samples_leaf`, `ccp_alpha`). Permutation importance is measured on the training CV folds.
- **Best settings:** `criterion="log_loss"`, `max_depth=25`, `min_samples_split=10`, `min_samples_leaf=2`, `max_features=0.7`,
  `ccp_alpha=0`, no class weights

| (14class, 15s) | Accuracy | Balanced acc. | Macro F1 | Weighted F1 | MCC |
|---|---:|---:|---:|---:|---:|
| Train | 0.923 | 0.898 | 0.897 | 0.923 | 0.914 |
| 5-fold group CV | 0.809 | 0.765 | 0.767 ± 0.010 | 0.809 | |
| Test (baseline, default settings) | 0.812 | 0.774 | 0.772 | 0.812 | 0.791 |
| **Test (tuned)** | **0.803** | **0.752** | **0.754** | **0.803** | **0.781** |

| Timeout (15s settings) | Test accuracy | Test macro F1 | Test MCC |
|---|---:|---:|---:|
| 15s | 0.803 | 0.754 | 0.781 |
| 30s | 0.794 | 0.746 | 0.768 |
| 60s | 0.770 | 0.720 | 0.742 |
| 120s | 0.760 | 0.704 | 0.716 |

**Key findings**

- The tuned tree is better in CV (0.767 vs 0.756) and half the size (1,051 vs 2,015 leaves), but the default tree scores higher on the
  test set (0.772 vs 0.754). The tuned tree is kept because settings are chosen by CV only, never by the test set.
- It beats tuned Logistic Regression (0.593) clearly, but stays below the other non-linear models (0.827 to 0.846): one tree has
  high variance, which Random Forest and XGBoost reduce by combining many trees.
- Most important features (permutation, training CV folds): `std_fiat`, `flowBytesPerSecond`, `mean_biat`, `min_biat`, `mean_flowiat`.
- An earlier version used 21 features with the wrong column names: CV macro F1 0.749, test 0.727.

### Random Forest (Member 3: Heshan Warnasiri)

- Notebook: `notebooks/06a_random_forest.ipynb` (plain-English explanation above every step)
- Results: `reports/results/random_forest/` (first fixed-settings version: `src/models/random_forest.py`,
  results and report in `reports/results/random_forest/first_version/`)
- Method: `RandomizedSearchCV` (40 settings) with group 5-fold CV on the training set, scoring macro F1;
  learning curve, validation curves (`max_depth`, `min_samples_leaf`), OOB score vs number of trees; test set used once.
  Permutation importance is measured on the training CV folds.
- Best settings: `n_estimators=400`, `max_depth=20`, `min_samples_leaf=2`, `min_samples_split=5`, `max_features=0.5`, no class weight

| 14class, 15s | Accuracy | Balanced acc. | Macro P | Macro R | Macro F1 | Weighted F1 | MCC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Train | 0.978 | 0.964 | 0.966 | 0.964 | 0.964 | 0.978 | 0.976 |
| 5-fold group CV | 0.865 | 0.828 | 0.844 | 0.828 | 0.835 ± 0.005 | 0.865 | 0.849 |
| Test (first version, fixed settings) | 0.866 | 0.819 | 0.836 | 0.819 | 0.826 | 0.866 | 0.851 |
| **Test (tuned)** | **0.865** | **0.821** | **0.837** | **0.821** | **0.828** | **0.865** | **0.850** |

| Timeout (14class) | CV macro F1 | Test accuracy | Test macro F1 | Test MCC |
|---|---:|---:|---:|---:|
| 15s | 0.835 | 0.865 | 0.828 | 0.850 |
| 30s | 0.810 | 0.863 | 0.821 | 0.846 |
| 60s | 0.784 | 0.850 | 0.809 | 0.832 |
| 120s | 0.769 | 0.828 | 0.788 | 0.796 |

7class (extra, same rows and test set as 14class): test macro F1 0.883 / 0.858 / 0.866 / 0.829 for 15 / 30 / 60 / 120s.

**Conclusions**

- Training scores near 1.0 are expected: every tree is grown deep on its own bootstrap sample. CV (0.835) and OOB (0.834) are the honest scores, and the test score (0.828) matches them.
- Tuning did not raise the test score over the first version (0.826), but it reduced overfitting (train/CV gap 0.17 to 0.13) by limiting depth and leaf size. Too much regularization (depth ≤ 10, leaf ≥ 8) underfits.
- More than about 200 trees does not help (OOB curve is flat); balanced class weights did not improve macro F1.
- Hardest pairs: `BROWSING` ↔ `VPN-BROWSING` (73 test flows), `VPN-BROWSING` ↔ `VPN-CHAT` (39), `VPN-CHAT` ↔ `VPN-FT` (39). Top features (permutation): `flowBytesPerSecond`, `min_biat`, `min_flowiat`, `min_fiat`, `duration`.
- The learning curve flattens over the last step, so better features would probably help more than more tuning; 120s (fewest rows) is the weakest timeout.

### SVM (Member 3: Heshan Warnasiri)

- Notebook: `notebooks/06b_svm.ipynb`
- Results: `reports/results/svm/`
- Pipeline: `log1p` (−1 codes set to 0) → `StandardScaler` → `SVC(random_state=42, cache_size=1000)`
- Method: `GridSearchCV` with group 5-fold CV, scoring macro F1, in two stages: coarse grid (linear / RBF / poly, C 0.1–1000, gamma, degree, class weight; 160 settings)
  on a stratified 30% subsample, then a refined RBF grid (C and gamma ×0.1 to ×10 around the coarse best) on the full training set.
  Validation curves for C and gamma, C × gamma heat map, learning curve; test set used once.
- Best settings: `kernel="rbf"`, `C=100`, `gamma=1`, no class weight

| 14class, 15s | Accuracy | Balanced acc. | Macro P | Macro R | Macro F1 | Weighted F1 | MCC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Train | 0.966 | 0.945 | 0.948 | 0.945 | 0.946 | 0.965 | 0.962 |
| 5-fold group CV | 0.865 | 0.833 | 0.838 | 0.833 | 0.834 ± 0.003 | 0.864 | 0.849 |
| **Test** | **0.861** | **0.828** | **0.830** | **0.828** | **0.828** | **0.861** | **0.845** |

| Kernel (full train, CV) | Train macro F1 | CV macro F1 |
|---|---:|---:|
| Linear (C=1000) | 0.633 | 0.624 |
| Polynomial (degree 3, C=1000, gamma=0.1) | 0.914 | 0.820 |
| **RBF (C=100, gamma=1)** | **0.947** | **0.834** |

| Timeout (14class) | CV macro F1 | Test accuracy | Test macro F1 | Test MCC |
|---|---:|---:|---:|---:|
| 15s | 0.834 | 0.861 | 0.828 | 0.845 |
| 30s | 0.814 | 0.859 | 0.828 | 0.841 |
| 60s | 0.776 | 0.840 | 0.801 | 0.821 |
| 120s | 0.770 | 0.820 | 0.785 | 0.787 |

Training takes about 3 s; prediction 0.31 ms per flow (5,883 support vectors = 41% of training rows).

**Conclusions**

- The class boundaries are non-linear: linear SVM 0.624 vs RBF 0.834 CV macro F1, which explains why Logistic Regression struggles.
- C and gamma control under/overfitting: small values underfit (both scores low and close), large values raise the training score while validation stops improving or drops. The tuned point has a train/CV gap of 0.11 (Random Forest 0.13).
- Test macro F1 0.828 matches CV (0.834). The SVM and the Random Forest have the same test macro F1; the SVM has the higher balanced accuracy (0.828 vs 0.821), the forest the higher accuracy and MCC. Both are below XGBoost (0.846).
- Same hardest pairs as the other models: `BROWSING` ↔ `VPN-BROWSING` (83), `VPN-BROWSING` ↔ `VPN-CHAT` (40), `VPN-CHAT` ↔ `VPN-FT` (33).
- Cost: needs scaling, slower prediction than trees, and the grid search on full data is expensive (hence the 30% coarse stage).

---

## Model comparison (14class, 15s, test set)

| Model | Member | Accuracy | Macro F1 | Balanced acc. | MCC | CV macro F1 |
|---|---|---:|---:|---:|---:|---:|
| Logistic Regression (first version, baseline) | Member 2 (Chandima Wanasinghe) | 0.475 | 0.297 | 0.306 | 0.406 | |
| Logistic Regression (first version, balanced) | Member 2 (Chandima Wanasinghe) | 0.431 | 0.348 | 0.403 | 0.387 | |
| Logistic Regression (log1p, tuned) | Member 2 (Chandima Wanasinghe) | 0.659 | 0.593 | 0.579 | 0.619 | 0.583 |
| ANN / MLP (tuned) | Member 2 (Chandima Wanasinghe) | 0.863 | 0.827 | 0.821 | 0.847 | 0.829 |
| **XGBoost (tuned)** | Member 4 (Sunera Nilwakke) | **0.881** | **0.846** | **0.840** | **0.867** | **0.847** |
| Decision Tree (tuned) | Member 4 (Sunera Nilwakke) | 0.803 | 0.754 | 0.752 | 0.781 | 0.767 |
| Random Forest (tuned) | Member 3 (Heshan Warnasiri) | 0.865 | 0.828 | 0.821 | 0.850 | 0.835 |
| SVM, RBF (tuned) | Member 3 (Heshan Warnasiri) | 0.861 | 0.828 | 0.828 | 0.845 | 0.834 |

Macro F1 on every timeout (each model uses its 15s settings on the other timeouts):

| Model | 15s | 30s | 60s | 120s |
|---|---:|---:|---:|---:|
| Logistic Regression (tuned) | 0.593 | 0.531 | 0.486 | 0.517 |
| ANN / MLP | 0.827 | 0.824 | 0.784 | 0.738 |
| XGBoost | 0.846 | 0.835 | 0.822 | 0.806 |
| Decision Tree | 0.754 | 0.746 | 0.720 | 0.704 |
| Random Forest | 0.828 | 0.821 | 0.809 | 0.788 |
| SVM | 0.828 | 0.828 | 0.801 | 0.785 |

**How to compare fairly:** XGBoost, the Decision Tree, the MLP, the SVM, Logistic Regression and the tuned Random Forest were all tuned with
the same group-aware 5-fold CV on the training set and use the same test set. The first-version Logistic Regression and
Random Forest rows use fixed settings without tuning. Differences of about 0.01 macro F1 are about the size of the CV
standard deviation (0.003 to 0.011).

---

## Evaluation rules (followed by every model; please keep them for new work)

- Use the files in `data/processed/` only. Do not re-split the data.
- Use all 23 features and the `label` column as the target (`load_split()` in `src/common/evaluation.py` does this).
- Use the **training set only** for tuning, cross validation and model explanations such as permutation importance.
  Use `group_id` with `StratifiedGroupKFold` to avoid leakage.
- Use the **test set once**, for the final result.
- Report at least: accuracy, macro F1, balanced accuracy, MCC.
- Save results in your own folder: `reports/results/<model_name>/` (saved models in a `model/` subfolder; they are not committed).
- If a model is tuned on 15s only, say so when you report the other timeouts.
- Work on your own branch and open a pull request into `main` (the keyword check below must pass).

---

## Conclusion

- **Non-linear models win clearly.** On 14class, 15s, XGBoost (test macro F1 0.846), Random Forest (0.828), SVM with RBF
  kernel (0.828) and ANN / MLP (0.827) are all far above tuned Logistic Regression (0.593). The class boundaries in the 23
  time-based features are curved, so a linear model cannot separate the 14 classes well.
- **XGBoost is the best model.** It is about 0.02 macro F1 ahead of the other three non-linear models on the test set and in CV
  (0.847 vs 0.829 to 0.835), which is larger than the CV standard deviations (0.003 to 0.011). It also has the best accuracy,
  balanced accuracy and MCC. Random Forest, SVM and MLP are very close to each other; the MLP has the smallest train/test gap.
- **No leakage, honest scores.** All tuning used group-aware 5-fold CV on the training set only, and every model's CV and
  test scores agree within about 0.015. Because near-duplicate flows from the same session can still be on both sides of the
  split (no session ID exists), all test scores are probably slightly optimistic, for every model in the same way.
- **The same mistakes appear in every non-linear model.** `BROWSING` ↔ `VPN-BROWSING`, `VPN-CHAT` ↔ `VPN-FT` and `VPN-BROWSING` ↔ `VPN-CHAT`
  are the most confused pairs. The VPN changes the content more than the timing, so this is a limit of the time-based features.
- **Shorter windows work best.** With the 15s settings, 15s gives the best test macro F1 for every model (for the SVM,
  15s and 30s are equal: 0.828), and 30s is close behind; 120s is the weakest for every model except Logistic Regression
  (60s), partly because it has the fewest rows. In the earlier results 60s looked about as good as 15s for XGBoost; that
  came partly from the wrong column names.
- **The real `min_fiat` / `min_biat` features matter.** They were missing from the earlier 21-feature files and are now among
  the top five permutation features for XGBoost and Random Forest; every tuned model improved after the fix
  (test macro F1: Logistic Regression 0.574 → 0.593, MLP 0.817 → 0.827, XGBoost 0.824 → 0.846, Random Forest 0.811 → 0.828,
  SVM 0.820 → 0.828).
- **Next steps:** more data for the small VPN classes, extra features such as packet sizes, or a two-step model (first the
  application type, then VPN or not). This is now possible because the 7class and 14class files share one test set.

---

## Corrections

An audit of the repository found the issues below. All of them are fixed, and all processed data, models, notebooks
and documents were re-run or rewritten.

| Issue | Fix |
|---|---|
| The 15s, 30s and 120s ARFF headers name the `fiat`/`biat` columns wrongly, so the 21 "common" features were different physical features in different files | `load_data.py` renames the columns by position to the 60s names; all files now use the same 23 correct features. Evidence in `notebooks/01_dataset_inspection.ipynb` |
| 7class files were split on their own, so a flow could be in the 14class train set and the 7class test set | 7class files are now the 14class split with `VPN-` removed from the label (same rows, same test set) |
| The dataset audit script treated the wrong 15s header as the correct schema | `src/preprocessing/01_audit_datasets.py` now treats the 60s header as correct and reports which files have the shifted header |
| XGBoost and Random Forest permutation importance used the test set | Both now measure it on the training CV folds (`cv_permutation_importance` in `src/models/member3_utils.py`) |
| XGBoost timeout table called "tuned" for every timeout | The settings are tuned on 15s only; the notebook and README now say so |
| README compared XGBoost with the untuned first Logistic Regression only (the "2.4x" claim) | Comparisons now use the tuned Logistic Regression (log1p, scaled, tuned with group CV) |
| Results in several places (`results/random_forest/`, `reports/figures/`, loose `reports/results/logreg_*.csv`, `artifacts/models/`) | Every model writes to `reports/results/<model>/`; first versions are in `first_version/` subfolders |
| Member labels for Random Forest were unclear and RF was missing from the model table | Member 3 = Random Forest and SVM, Member 4 = XGBoost; all models are in the comparison table |
| `notebooks/01_dataset_inspection.ipynb` and `data/README.md` were empty | Both written |
| `requirements.txt` had no versions | Exact versions pinned |
| `min_flowiat` values below -1 were not documented | Counted and documented (kept unchanged) |
| Group split removes only exact duplicates | Stated as a limitation (no session ID exists in the data) |

---

## Branch protection checks

Every push and every pull request into `main` runs `.github/workflows/protect-main.yml`. It fails if any commit message, author or committer, file name or file content mentions the blocked AI keywords (including `Co-Authored-By` trailers; GitHub's automatic "Merge pull request #N from ..." line is skipped), and it fails if `main` is force-pushed.

To catch this before pushing, enable the local hook once:

```bash
git config core.hooksPath scripts/hooks
```
