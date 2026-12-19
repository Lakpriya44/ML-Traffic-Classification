# Data

## `raw/Scenario_B/`

Original ISCX VPN-nonVPN 2016, Scenario B (time-based features) ARFF files. They are only read, never changed.

| File | Task | Labels |
|---|---|---|
| `TimeBasedFeatures-Dataset-{15,30,60,120}s.arff` | 14class | 7 traffic types, each normal or `VPN-` (e.g. `CHAT`, `VPN-CHAT`) |
| `Allinone/TimeBasedFeatures-Dataset-{15,30,60,120}s-AllinOne.arff` | 7class | `BROWSING`, `CHAT`, `FT`, `MAIL`, `P2P`, `STREAMING`, `VOIP` |

Each file has 23 time-based features and the label column `class1`.

### Column-name problem in the 15s, 30s and 120s files

The headers of the 15s, 30s and 120s files (normal and AllinOne) name the `fiat`/`biat` columns wrongly:

| Position | Header in 15s / 30s / 120s files | Real content (= 60s header) |
|---:|---|---|
| 1, 2 | `total_fiat`, `total_biat` | `min_fiat`, `min_biat` |
| 3, 4 | `min_fiat`, `min_biat` | `max_fiat`, `max_biat` |
| 5, 6 | `max_fiat`, `max_biat` | `mean_fiat`, `mean_biat` |
| 7, 8 | `mean_fiat`, `mean_biat` | `std_fiat`, `std_biat` |

All 8 files store the same 23 features in the same order (the 60s order). With the 60s names, `min <= mean <= max`
holds for every row once rounding of the stored mean is allowed for, and `max_fiat <= duration` holds for every row;
with the 15s header names `min <= mean <= max` holds for 0% of rows. `src/load_data.py` renames the columns of these
files by position when it loads them. Evidence: `notebooks/01_dataset_inspection.ipynb`.

The AllinOne file of each timeout has exactly the same rows (same order, same values) as the normal file, with `VPN-`
removed from the label.

## `processed/`

Made by `src/build_processed.py` (run from `src/`: `python build_processed.py`).

Files: `{task}_{timeout}s_train.csv` and `{task}_{timeout}s_test.csv` for `task` in `14class`, `7class` and
`timeout` in 15, 30, 60, 120, plus `processing_summary.csv`.

Columns:

- 23 features: `duration`, `min_fiat`, `min_biat`, `max_fiat`, `max_biat`, `mean_fiat`, `mean_biat`, `std_fiat`,
  `std_biat`, `flowPktsPerSecond`, `flowBytesPerSecond`, `min_flowiat`, `max_flowiat`, `mean_flowiat`, `std_flowiat`,
  `min_active`, `mean_active`, `max_active`, `std_active`, `min_idle`, `mean_idle`, `max_idle`, `std_idle`
- `label`: the class
- `group_id`: rows with identical features share the same id (use it as `groups` in `StratifiedGroupKFold`)
- `conflict_flag`: 1 if the same features appear with more than one label in this task

How they are made:

1. 14class: remove extra exact duplicates (same features and same label).
2. 14class: give identical feature vectors the same `group_id`; flag label conflicts (kept, not removed).
3. 14class: group-aware, stratified 80/20 split (`StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`,
   first fold = test). No `group_id` is in both train and test.
4. 7class: the 14class train and test files with `VPN-` removed from the label. Row *i* of a 7class file is row *i*
   of the matching 14class file, so both tasks share one test set. `conflict_flag` is recomputed with the 7-class labels.
   Rows that were, for example, `CHAT` and `VPN-CHAT` with identical features become exact duplicates in 7class
   (14 to 31 per timeout, see `duplicate_rows_kept`); they are kept so the rows line up, and they always share a
   `group_id`, so they are always in the same split.

| Timeout | Raw rows | After dedup | Train | Test | Conflict rows (14class) |
|---|---:|---:|---:|---:|---:|
| 15s | 18,758 | 18,074 | 14,459 | 3,615 | 100 |
| 30s | 14,651 | 13,638 | 10,910 | 2,728 | 83 |
| 60s | 15,515 | 14,729 | 11,783 | 2,946 | 174 |
| 120s | 10,782 | 9,589 | 7,671 | 1,918 | 173 |

### Data notes

- Many features use `-1` as a "not available" code (for example about 60% of rows for the `active`/`idle` min/max
  features at 15s). These values are kept.
- `min_flowiat` has values below -1 (as low as -1,247), which are impossible for a time gap: 127, 102, 92 and 84 rows
  in the 15s, 30s, 60s and 120s raw files. They are kept unchanged. Tree models are not affected, and the `log1p`
  step used by Logistic Regression, the MLP and the SVM clips negative values to 0.
- The `mean_*` columns are stored rounded to about 3 significant digits.
- Only identical feature vectors are kept together by the split. Flows from the same capture session can be very
  similar without being identical, and the files have no session ID, so test scores are probably slightly optimistic.
