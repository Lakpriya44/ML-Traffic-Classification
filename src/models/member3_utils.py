"""Small helpers used by Member 3's notebooks (Random Forest and SVM).

The shared metrics, plots and data loading live in src/common/evaluation.py.
This file only adds the few extra things my two notebooks need.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import make_scorer, matthews_corrcoef
from sklearn.model_selection import cross_validate
from sklearn.preprocessing import FunctionTransformer

from common.evaluation import DATA_DIR, get_cv


def check_data(task="14class", timeout=15):
    """My data-safety checks (kept from my first Random Forest script).

    1. No missing (NaN) or infinite feature values in train or test.
    2. No group_id appears in both train and test (identical flows never leak into the test set).
    3. Every test class also exists in train.
    """
    tr = pd.read_csv(DATA_DIR / f"{task}_{timeout}s_train.csv")
    te = pd.read_csv(DATA_DIR / f"{task}_{timeout}s_test.csv")
    feats = [c for c in tr.columns if c not in ("label", "group_id", "conflict_flag")]
    for name, df in (("train", tr), ("test", te)):
        X = df[feats].to_numpy(dtype=np.float64)
        assert not np.isnan(X).any(), f"NaN values in {name}"
        assert np.isfinite(X).all(), f"Infinite values in {name}"
    overlap = set(tr.group_id) & set(te.group_id)
    assert not overlap, f"{len(overlap)} group_ids appear in both train and test"
    assert set(te.label) <= set(tr.label), "Test has a class that train does not have"
    return {"task": task, "timeout": timeout, "train_rows": len(tr), "test_rows": len(te),
            "nan_or_inf": 0, "group_overlap": len(overlap)}


def clip_log1p(X):
    """Set the -1 'not available' codes to 0, then apply log(1 + x) to squash huge values."""
    return np.log1p(np.clip(X, 0, None))


def log1p_step():
    """Pipeline step that applies clip_log1p (same preprocessing as Member 2 uses)."""
    return FunctionTransformer(clip_log1p)


# Names match the keys of all_metrics() in src/common/evaluation.py
SCORERS = {
    "accuracy": "accuracy",
    "balanced_accuracy": "balanced_accuracy",
    "macro_precision": "precision_macro",
    "macro_recall": "recall_macro",
    "macro_f1": "f1_macro",
    "weighted_precision": "precision_weighted",
    "weighted_recall": "recall_weighted",
    "weighted_f1": "f1_weighted",
    "mcc": make_scorer(matthews_corrcoef),
}


def cv_all_metrics(estimator, X, y, groups, n_jobs=-1):
    """5-fold group CV on the TRAIN set. Returns {metric: array of 5 fold scores} for save_results()."""
    res = cross_validate(estimator, X, y, groups=groups, cv=get_cv(), scoring=SCORERS, n_jobs=n_jobs)
    return {name: res[f"test_{name}"] for name in SCORERS}


def top_confused_pairs(cm_counts, n=3):
    """Class pairs that are mixed up most often (A predicted as B plus B predicted as A).

    cm_counts: confusion matrix DataFrame (rows = true class, columns = predicted class).
    """
    labels = list(cm_counts.index)
    rows = []
    for i, a in enumerate(labels):
        for b in labels[i + 1:]:
            a_as_b = int(cm_counts.loc[a, b])
            b_as_a = int(cm_counts.loc[b, a])
            rows.append({"class_a": a, "class_b": b, "a_predicted_as_b": a_as_b,
                         "b_predicted_as_a": b_as_a, "total_confusions": a_as_b + b_as_a})
    return pd.DataFrame(rows).sort_values("total_confusions", ascending=False).head(n).reset_index(drop=True)


def cv_permutation_importance(estimator, X, y, groups, scoring="f1_macro", n_repeats=5,
                              balanced_weights=False, n_jobs=1, random_state=42):
    """Permutation importance measured on the group-aware CV folds of the TRAINING set.

    For each of the 5 folds the model is trained on the other 4 folds, then each feature is shuffled
    on the held-out fold and the drop in the score is recorded. The test set is not used, so it stays
    untouched until the final evaluation. Returns a DataFrame (one row per feature) with the mean and
    standard deviation over all folds and repeats.

    balanced_weights=True passes balanced sample weights (computed on the training part of each fold)
    to fit(), for models such as XGBoost that take sample_weight instead of class_weight.
    """
    from sklearn.base import clone
    from sklearn.inspection import permutation_importance
    from sklearn.utils.class_weight import compute_sample_weight

    y = np.asarray(y)
    drops = []
    for tr_idx, va_idx in get_cv().split(X, y, groups=groups):
        model = clone(estimator)
        fit_kw = {"sample_weight": compute_sample_weight("balanced", y[tr_idx])} if balanced_weights else {}
        model.fit(X.iloc[tr_idx], y[tr_idx], **fit_kw)
        res = permutation_importance(model, X.iloc[va_idx], y[va_idx], scoring=scoring,
                                     n_repeats=n_repeats, random_state=random_state, n_jobs=n_jobs)
        drops.append(res.importances)  # shape (n_features, n_repeats)
    drops = np.concatenate(drops, axis=1)
    return pd.DataFrame({"permutation_mean": drops.mean(axis=1),
                         "permutation_std": drops.std(axis=1)}, index=X.columns)
