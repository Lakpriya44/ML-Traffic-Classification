"""
build_processed.py
Builds processed train/test CSV files for all timeouts and both tasks.

Policy:
  - all 23 time-based features (load_data.load_arff fixes the wrong column
    names of the 15s, 30s and 120s files, so every file has the same features)
  - 14class: remove extra exact duplicates (same features + same label)
  - 14class: keep conflicting rows (same features, different labels), flagged
    in 'conflict_flag'
  - 14class: group-aware, stratified 80/20 split (identical feature vectors
    never appear in both train and test)
  - 7class: derived from the 14class split by mapping VPN-X -> X, so the 7class
    files have exactly the same rows, groups and test set as the 14class files
    (row i of 7class_*_test.csv is row i of 14class_*_test.csv). The AllinOne
    ARFF files are only used to check, row by row, that this mapping gives
    exactly their labels and features.
Original ARFF files are never modified.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from load_data import load_arff, TIMEOUTS, PROJECT_ROOT, FEATURES

SEED = 42
OUT_DIR = PROJECT_ROOT / "data" / "processed"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def to_7class(labels):
    """VPN-CHAT -> CHAT, CHAT -> CHAT, ..."""
    return labels.str.replace("VPN-", "", regex=False)


def check_allinone_matches(timeout):
    """The AllinOne file must be the 14class file with 'VPN-' removed from the label,
    row by row (same order, same feature values)."""
    normal, _ = load_arff(timeout, "14class")
    allin, _ = load_arff(timeout, "7class")
    assert len(normal) == len(allin), f"{timeout}s: row counts differ"
    assert np.array_equal(normal[FEATURES].to_numpy(), allin[FEATURES].to_numpy()), \
        f"{timeout}s: feature values differ"
    assert (to_7class(normal["label"]) == allin["label"]).all(), f"{timeout}s: labels differ"
    return len(allin)


def build_14class(timeout):
    df, _ = load_arff(timeout, "14class")
    d = df[FEATURES + ["label"]].copy()
    rows_raw = len(d)
    min_flowiat_below_minus1 = int((d["min_flowiat"] < -1).sum())

    # 1) remove extra exact duplicates
    d = d.drop_duplicates(keep="first").reset_index(drop=True)

    # 2) group id: rows with identical features share the same id
    d["group_id"] = d.groupby(FEATURES, sort=False).ngroup()

    # 3) conflict flag: 1 if the same features appear with more than one label
    d["conflict_flag"] = (d.groupby("group_id")["label"].transform("nunique") > 1).astype(int)

    # 4) group-aware stratified split: first fold of 5 = ~20% test
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    train_idx, test_idx = next(sgkf.split(d[FEATURES], d["label"], groups=d["group_id"]))
    train = d.iloc[train_idx].reset_index(drop=True)
    test = d.iloc[test_idx].reset_index(drop=True)

    # 5) safety check: no group appears in both train and test
    overlap = set(train["group_id"]) & set(test["group_id"])
    assert len(overlap) == 0, "Group leakage detected!"

    train.to_csv(OUT_DIR / f"14class_{timeout}s_train.csv", index=False)
    test.to_csv(OUT_DIR / f"14class_{timeout}s_test.csv", index=False)

    return {
        "timeout": timeout,
        "task": "14class",
        "n_features": len(FEATURES),
        "rows_raw": rows_raw,
        "rows_after_dedup": len(d),
        "train_rows": len(train),
        "test_rows": len(test),
        "conflict_rows_total": int(d["conflict_flag"].sum()),
        "duplicate_rows_kept": 0,
        "group_overlap": len(overlap),
        "min_class_train": int(train["label"].value_counts().min()),
        "min_class_test": int(test["label"].value_counts().min()),
        "min_flowiat_below_minus1_raw": min_flowiat_below_minus1,
    }


def build_7class(timeout):
    """7class = the 14class split with labels mapped VPN-X -> X.

    group_id is kept (it depends on the features only). conflict_flag is
    recomputed with the 7-class labels. Rows that were CHAT and VPN-CHAT with
    identical features become exact duplicates here; they are kept so the rows
    line up with the 14class files. They always share a group_id, so they are
    always in the same split (no leakage)."""
    rows_raw = check_allinone_matches(timeout)
    parts = {}
    for part in ["train", "test"]:
        d = pd.read_csv(OUT_DIR / f"14class_{timeout}s_{part}.csv")
        d["label"] = to_7class(d["label"])
        parts[part] = d
    both = pd.concat(parts.values(), ignore_index=True)
    n_labels = both.groupby("group_id")["label"].nunique()
    for part, d in parts.items():
        d["conflict_flag"] = (d["group_id"].map(n_labels) > 1).astype(int)
        d.to_csv(OUT_DIR / f"7class_{timeout}s_{part}.csv", index=False)
    both = pd.concat(parts.values(), ignore_index=True)
    overlap = set(parts["train"]["group_id"]) & set(parts["test"]["group_id"])
    assert len(overlap) == 0, "Group leakage detected!"

    return {
        "timeout": timeout,
        "task": "7class",
        "n_features": len(FEATURES),
        "rows_raw": rows_raw,
        "rows_after_dedup": len(both),
        "train_rows": len(parts["train"]),
        "test_rows": len(parts["test"]),
        "conflict_rows_total": int(both["conflict_flag"].sum()),
        "duplicate_rows_kept": int(both.duplicated(FEATURES + ["label"]).sum()),
        "group_overlap": len(overlap),
        "min_class_train": int(parts["train"]["label"].value_counts().min()),
        "min_class_test": int(parts["test"]["label"].value_counts().min()),
        "min_flowiat_below_minus1_raw": int((load_arff(timeout, "7class")[0]["min_flowiat"] < -1).sum()),
    }


if __name__ == "__main__":
    summary = [build_14class(t) for t in TIMEOUTS]
    summary += [build_7class(t) for t in TIMEOUTS]

    summary_df = pd.DataFrame(summary)
    summary_df.to_csv(OUT_DIR / "processing_summary.csv", index=False)

    pd.set_option("display.width", 250)
    print(summary_df.to_string(index=False))

    # 7class rows must line up with 14class rows
    for t in TIMEOUTS:
        for part in ["train", "test"]:
            a = pd.read_csv(OUT_DIR / f"14class_{t}s_{part}.csv")
            b = pd.read_csv(OUT_DIR / f"7class_{t}s_{part}.csv")
            assert a[FEATURES + ["group_id"]].equals(b[FEATURES + ["group_id"]])
            assert (to_7class(a["label"]) == b["label"]).all()
    print("\n7class files have the same rows (same order) as the 14class files: OK")

    # Class balance check for the 15s development datasets
    for task in ["14class", "7class"]:
        tr = pd.read_csv(OUT_DIR / f"{task}_15s_train.csv")
        te = pd.read_csv(OUT_DIR / f"{task}_15s_test.csv")
        table = pd.DataFrame({
            "train": tr["label"].value_counts(),
            "test": te["label"].value_counts(),
        })
        table["test_share_%"] = (100 * table["test"] / (table["train"] + table["test"])).round(1)
        print(f"\n=== 15s {task}: train/test class counts ===")
        print(table.to_string())

    print("\nColumns in a saved file:")
    print(list(pd.read_csv(OUT_DIR / "14class_15s_train.csv", nrows=1).columns))
    print("\nFiles saved in:", OUT_DIR)
