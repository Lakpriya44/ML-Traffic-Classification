"""
load_data.py
Reusable loader for the ISCX-VPN-NonVPN-2016 Scenario B ARFF files.
Original files are only READ, never modified.

Column-name fix (important)
---------------------------
All 8 ARFF files store the same 23 features in the same physical order.
Only the header text differs:

  * 60s files (correct header):
        duration, min_fiat, min_biat, max_fiat, max_biat, mean_fiat, mean_biat,
        std_fiat, std_biat, ...
  * 15s, 30s and 120s files (wrong header):
        duration, total_fiat, total_biat, min_fiat, min_biat, max_fiat, max_biat,
        mean_fiat, mean_biat, ...

The values in the 15/30/120s files follow the 60s order: the column called
"total_fiat" really holds min_fiat, "min_fiat" holds max_fiat, "max_fiat" holds
mean_fiat and "mean_fiat" holds std_fiat (same for biat). Evidence: with the
60s names, min <= mean <= max holds for 87-95% of rows in every file (about
100% once the rounding of the stored mean is allowed for) and max_fiat <= duration
holds for 100%; with the 15s header names, min <= mean <= max
holds for 0% of rows (see check_column_order() and
notebooks/01_dataset_inspection.ipynb).

load_arff() therefore renames the columns of the wrong-header files BY POSITION
to the 60s names (FEATURES), so every loaded dataframe has the same 23 correctly
named features.

Running this file directly checks all 8 files and prints a report.
"""

from io import StringIO
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy.io import arff

# ---- Paths (project root = the folder above src/) ----
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "Scenario_B"
ALLINONE_DIR = RAW_DIR / "Allinone"

TIMEOUTS = [15, 30, 60, 120]
TARGET_COLUMN = "class1"

# Correct feature names, in file order (= header of the 60s files).
FEATURES = [
    "duration",
    "min_fiat", "min_biat", "max_fiat", "max_biat",
    "mean_fiat", "mean_biat", "std_fiat", "std_biat",
    "flowPktsPerSecond", "flowBytesPerSecond",
    "min_flowiat", "max_flowiat", "mean_flowiat", "std_flowiat",
    "min_active", "mean_active", "max_active", "std_active",
    "min_idle", "mean_idle", "max_idle", "std_idle",
]

# Wrong header text used by the 15s, 30s and 120s files (same values, same order
# as FEATURES; only the names are shifted).
WRONG_HEADER = [
    "duration",
    "total_fiat", "total_biat", "min_fiat", "min_biat",
    "max_fiat", "max_biat", "mean_fiat", "mean_biat",
    "flowPktsPerSecond", "flowBytesPerSecond",
    "min_flowiat", "max_flowiat", "mean_flowiat", "std_flowiat",
    "min_active", "mean_active", "max_active", "std_active",
    "min_idle", "mean_idle", "max_idle", "std_idle",
]


def get_path(timeout, task):
    """task = '14class' (Normal files) or '7class' (AllinOne files)."""
    if task == "14class":
        return RAW_DIR / f"TimeBasedFeatures-Dataset-{timeout}s.arff"
    elif task == "7class":
        return (
            ALLINONE_DIR
            / f"TimeBasedFeatures-Dataset-{timeout}s-AllinOne.arff"
        )
    raise ValueError("task must be '14class' or '7class'")


def load_arff(timeout, task, fix_header=True):
    """
    Load one ARFF file and return (dataframe, info).
    - decodes the target from bytes to normal strings
    - removes completely blank rows IN MEMORY only (the file is untouched)
    - the target column is renamed to 'label'
    - fix_header=True (default): files with the wrong header (15s, 30s, 120s)
      get their feature columns renamed by position to FEATURES.
      Use fix_header=False only to look at the original header text.
    """
    path = get_path(timeout, task)
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

    raw_text = path.read_text(encoding="utf-8-sig")
    lines = raw_text.splitlines()

    cleaned_lines = []
    in_data_section = False
    n_blank = 0
    attr_count = 0

    for line in lines:
        stripped = line.strip()

        if not in_data_section:
            if stripped.lower().startswith("@attribute"):
                attr_count += 1
            elif stripped.lower().startswith("@data"):
                in_data_section = True
                cleaned_lines.append("@data")
                continue
            cleaned_lines.append(line)
            continue

        # Inside @data section: skip blank lines, comments, and comma-only records
        if not stripped or stripped.startswith("%"):
            continue
        if re.fullmatch(r",+", stripped):
            n_blank += 1
            continue

        # Convert any empty fields ("") to ARFF missing marker "?" and pad short rows
        fields = [
            f.strip() if f.strip() != "" else "?" for f in stripped.split(",")
        ]
        if len(fields) < attr_count:
            fields.extend(["?"] * (attr_count - len(fields)))

        cleaned_lines.append(",".join(fields))

    data, _meta = arff.loadarff(StringIO("\n".join(cleaned_lines)))
    df = pd.DataFrame(data)
    rows_raw = len(df) + n_blank

    # Decode target from bytes (b'VOIP') to str ('VOIP')
    target = df[TARGET_COLUMN].apply(
        lambda v: (
            v.decode("utf-8").strip() if isinstance(v, bytes) else str(v).strip()
        )
    )
    target = target.replace("?", np.nan)
    features = df.drop(columns=[TARGET_COLUMN]).apply(
        pd.to_numeric, errors="coerce"
    )

    header = list(features.columns)
    if header == WRONG_HEADER:
        header_status = "wrong (renamed by position)" if fix_header else "wrong (not renamed)"
        if fix_header:
            features.columns = FEATURES
    elif header == FEATURES:
        header_status = "correct"
    else:
        raise ValueError(f"Unknown feature header in {path.name}: {header}")

    out = features.copy()
    out["label"] = target

    info = {"rows_raw": rows_raw, "blank_rows_dropped": n_blank,
            "original_header": header, "header_status": header_status}
    return out, info


def check_column_order(df):
    """Sanity checks that only hold if the fiat/biat columns are named correctly.

    Returns the share of rows (with all fiat/biat values >= 0) where
      - min_fiat <= mean_fiat <= max_fiat (and the same for biat), exactly and
        allowing 1% rounding error in the stored mean
      - max_fiat <= duration and max_biat <= duration
    """
    cols = ["min_fiat", "max_fiat", "mean_fiat", "min_biat", "max_biat", "mean_biat"]
    ok = (df[cols] >= 0).all(axis=1) & (df["duration"] > 0)
    d = df[ok]
    fiat = (d.min_fiat <= d.mean_fiat) & (d.mean_fiat <= d.max_fiat)
    biat = (d.min_biat <= d.mean_biat) & (d.mean_biat <= d.max_biat)
    # The mean columns are stored rounded to about 3 significant digits
    # (e.g. 14,512,571 -> 14,500,000), so allow 1% rounding error.
    tol = 0.01
    fiat_tol = (d.min_fiat <= d.mean_fiat * (1 + tol)) & (d.mean_fiat <= d.max_fiat * (1 + tol))
    biat_tol = (d.min_biat <= d.mean_biat * (1 + tol)) & (d.mean_biat <= d.max_biat * (1 + tol))
    return {
        "rows_checked": int(ok.sum()),
        "min<=mean<=max (fiat)": float(fiat.mean()),
        "min<=mean<=max (biat)": float(biat.mean()),
        "min<=mean<=max, 1% rounding (fiat)": float(fiat_tol.mean()),
        "min<=mean<=max, 1% rounding (biat)": float(biat_tol.mean()),
        "max_fiat<=duration": float((d.max_fiat <= d.duration).mean()),
        "max_biat<=duration": float((d.max_biat <= d.duration).mean()),
    }


def check_all():
    reports = []
    feature_sets = {}

    for task in ["14class", "7class"]:
        for t in TIMEOUTS:
            df, info = load_arff(t, task)
            feats = [c for c in df.columns if c != "label"]
            feature_sets[(t, task)] = feats
            arr = df[feats].to_numpy(dtype="float64")

            reports.append(
                {
                    "timeout": t,
                    "task": task,
                    "rows_raw": info["rows_raw"],
                    "blank_dropped": info["blank_rows_dropped"],
                    "rows_final": len(df),
                    "n_features": len(feats),
                    "missing": int(np.isnan(arr).sum()),
                    "infinite": int(np.isinf(arr).sum()),
                    "n_classes": df["label"].nunique(),
                }
            )

    report_df = pd.DataFrame(reports)
    pd.set_option("display.width", 200)
    print("\n=== FILE CHECK (all 8 files) ===")
    print(report_df.to_string(index=False))

    # ---- Feature schema after the header fix ----
    print("\n=== FEATURE SCHEMA (after renaming the wrong headers) ===")
    for key, feats in feature_sets.items():
        print(f"  {key[1]:8s} {key[0]:>3d}s  same 23 features as the 60s file: {feats == FEATURES}")

    # ---- Column-order sanity check: wrong names vs fixed names ----
    print("\n=== COLUMN-ORDER CHECK (share of rows) ===")
    rows = []
    for task in ["14class", "7class"]:
        for t in TIMEOUTS:
            raw, info = load_arff(t, task, fix_header=False)
            fixed, _ = load_arff(t, task)
            r = {"timeout": t, "task": task, "header": info["header_status"]}
            if info["header_status"].startswith("wrong"):
                mm = raw[(raw[["min_fiat", "max_fiat", "mean_fiat"]] >= 0).all(axis=1)]
                r["min<=mean<=max with ORIGINAL names"] = float(
                    ((mm.min_fiat <= mm.mean_fiat) & (mm.mean_fiat <= mm.max_fiat)).mean())
            r.update({f"fixed: {k}": v for k, v in check_column_order(fixed).items() if k != "rows_checked"})
            rows.append(r)
    print(pd.DataFrame(rows).round(3).to_string(index=False))

    # ---- Labels ----
    print("\n=== LABELS ===")
    for task in ["14class", "7class"]:
        for t in TIMEOUTS:
            df, _ = load_arff(t, task)
            print(
                f"{task} {t}s ({df['label'].nunique()} classes): {sorted(df['label'].unique())}"
            )


if __name__ == "__main__":
    check_all()