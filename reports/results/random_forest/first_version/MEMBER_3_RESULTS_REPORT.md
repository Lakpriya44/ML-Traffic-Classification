# Member 3 – Random Forest first version (fixed settings)

> This is the **first version** of the Random Forest (fixed settings, no tuning), kept as the baseline.
> The tuned Random Forest is in `notebooks/06a_random_forest.ipynb` and `reports/results/random_forest/`.
> Member 3 also built the SVM (`notebooks/06b_svm.ipynb`). XGBoost (`notebooks/02_xgboost_model.ipynb`) is Member 4's model.
> Script: `src/models/random_forest.py`; outputs in this folder. All numbers below were re-run on the corrected
> 23-feature processed files.

## What was implemented

Eight Random Forest models were trained: 7-class and 14-class classification for the 15s, 30s, 60s and 120s datasets.
The implementation uses the existing processed train/test CSV files from Member 1. No new train/test split was created.

## Input data and safeguards

- All 23 numerical flow-feature columns are used as predictors (correct names after the column fix in `src/load_data.py`).
- `label` is the target column.
- `group_id` and `conflict_flag` are excluded from model inputs.
- The script checks feature-column consistency, missing values, non-finite values, test-class coverage and train/test group overlap.
- All eight experiments had zero overlapping group IDs between their existing train and test partitions.
- Random Forest does not require feature scaling, so the processed numerical features are used without standardization.

## Random Forest baseline configuration

- `n_estimators=300`
- `criterion="gini"`
- `max_features="sqrt"`
- `bootstrap=True`
- `random_state=42`
- `n_jobs=-1`

This is a fixed baseline configuration with no hyperparameter tuning (the tuned version is `notebooks/06a_random_forest.ipynb`).

## Evaluation results

| Task | Timeout | Accuracy | Macro-F1 | Balanced accuracy | MCC |
|---|---:|---:|---:|---:|---:|
| 7class | 15s | 0.9051 | 0.8738 | 0.8662 | 0.8807 |
| 7class | 30s | 0.9025 | 0.8676 | 0.8570 | 0.8744 |
| 7class | 60s | 0.8941 | 0.8548 | 0.8453 | 0.8654 |
| 7class | 120s | 0.8811 | 0.8187 | 0.7957 | 0.8279 |
| 14class | 15s | 0.8664 | 0.8261 | 0.8193 | 0.8508 |
| 14class | 30s | 0.8614 | 0.8226 | 0.8175 | 0.8438 |
| 14class | 60s | 0.8425 | 0.7975 | 0.7874 | 0.8235 |
| 14class | 120s | 0.8279 | 0.7772 | 0.7597 | 0.7962 |

## Observations

- The highest 7-class Macro-F1 was 0.8738 on the 15-second dataset.
- The highest 14-class Macro-F1 was 0.8261 on the 15-second dataset.
- The 7-class results were stronger than the corresponding 14-class results in these experiments.
- The 120-second dataset had the lowest Macro-F1 for both classification tasks.
- These are results from separately prepared datasets (the 120s files also have the fewest rows); they do not prove that timeout duration alone caused the differences.
- The 7class files contain the same rows and test set as the 14class files (only `VPN-` is removed from the label), so the two tasks are evaluated on the same flows.

## Runtime and saved artifacts

Training time, full-test inference time, per-flow latency and model size are recorded in `random_forest_summary.csv`. Timing depends on the hardware and software environment.

Each experiment has a saved model (`model/`, not committed to git), prediction CSV, classification report, confusion matrix (CSV and PNG), feature-importance CSV and PNG, and metadata JSON.

## Notes

- All models use the same processed train/test files, so the results can be compared with the other members' models.
- Impurity-based feature importance describes how the fitted trees used features; it does not establish causation.
- Earlier versions of this report used 21 features because the 15s, 30s and 120s ARFF headers name the `fiat`/`biat`
  columns wrongly. After the fix all 23 features (the number in the proposal) are used.

## Verification

All eight saved model files were reloaded after the re-run and their predictions were checked against the stored prediction CSVs; all matched.
