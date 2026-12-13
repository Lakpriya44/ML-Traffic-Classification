"""Small helpers used by Member 2's notebooks (Logistic Regression and ANN).

Kept in one file so both notebooks use exactly the same preprocessing and scoring.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import make_scorer, matthews_corrcoef
from sklearn.model_selection import cross_validate
from sklearn.preprocessing import FunctionTransformer

from common.evaluation import get_cv


def clip_log1p(X):
    """Set negative values (the -1 'missing' codes) to 0, then apply log(1 + x).

    The rate and time features are very skewed (from 0 up to about 6e8), so log1p
    squashes the big values and makes the data more suitable for linear models and ANNs.
    """
    return np.log1p(np.clip(X, 0, None))


def log1p_step():
    """The first step of the pipeline: a FunctionTransformer that calls clip_log1p."""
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


def cv_all_metrics(estimator, X, y, groups):
    """5-fold group cross validation on the TRAIN set, returning every metric for every fold.

    Returns a dict {metric_name: array of 5 fold scores}, which is what save_results() expects.
    """
    res = cross_validate(estimator, X, y, groups=groups, cv=get_cv(), scoring=SCORERS, n_jobs=-1)
    return {name: res[f"test_{name}"] for name in SCORERS}


def top_confused_pairs(cm_counts, n=3):
    """Find the class pairs that are mixed up most often (both directions added together).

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
    return (pd.DataFrame(rows).sort_values("total_confusions", ascending=False)
            .head(n).reset_index(drop=True))
