"""Shared evaluation helpers. Every model uses these so results are comparable."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedGroupKFold, learning_curve, validation_curve
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_score, recall_score,
                             f1_score, matthews_corrcoef, classification_report, confusion_matrix,
                             ConfusionMatrixDisplay)

SEED = 42
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "processed"
DROP = ["label", "group_id", "conflict_flag"]

def load_split(task="14class", timeout=15):
    tr = pd.read_csv(DATA_DIR / f"{task}_{timeout}s_train.csv")
    te = pd.read_csv(DATA_DIR / f"{task}_{timeout}s_test.csv")
    feats = [c for c in tr.columns if c not in DROP]
    return tr[feats], tr["label"], tr["group_id"], te[feats], te["label"]

def get_cv():
    return StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)

def all_metrics(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "weighted_precision": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "weighted_recall": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "mcc": matthews_corrcoef(y_true, y_pred),
    }

def save_results(model_name, y_train, train_pred, y_test, test_pred, cv_scores=None, out_root=None):
    """Writes metrics_summary.csv, classification_report.csv, confusion matrices (counts + normalized)."""
    out = Path(out_root or ROOT / "reports" / "results" / model_name); out.mkdir(parents=True, exist_ok=True)
    rows = {"train": all_metrics(y_train, train_pred), "test": all_metrics(y_test, test_pred)}
    if cv_scores is not None:  # dict metric -> array of fold scores
        rows["cv_mean"] = {k: float(np.mean(v)) for k, v in cv_scores.items()}
        rows["cv_std"] = {k: float(np.std(v)) for k, v in cv_scores.items()}
    summary = pd.DataFrame(rows).T
    summary["train_test_gap_macro_f1"] = rows["train"]["macro_f1"] - rows["test"]["macro_f1"]
    summary.to_csv(out / "metrics_summary.csv")
    pd.DataFrame(classification_report(y_test, test_pred, output_dict=True, zero_division=0)).T.to_csv(
        out / "classification_report.csv")
    labels = sorted(pd.unique(pd.concat([pd.Series(y_test), pd.Series(test_pred)])))
    for norm, tag in [(None, "counts"), ("true", "normalized")]:
        cm = confusion_matrix(y_test, test_pred, labels=labels, normalize=norm)
        pd.DataFrame(cm, index=labels, columns=labels).to_csv(out / f"confusion_matrix_{tag}.csv")
        fig, ax = plt.subplots(figsize=(11, 9))
        ConfusionMatrixDisplay(cm, display_labels=labels).plot(ax=ax, xticks_rotation=90, colorbar=False,
                                                               values_format=".2f" if norm else "d")
        ax.set_title(f"{model_name} confusion matrix ({tag})"); fig.tight_layout()
        fig.savefig(out / f"confusion_matrix_{tag}.png", dpi=150); plt.close(fig)
    return summary

def plot_learning_curve(model_name, estimator, X, y, groups, out_root=None):
    out = Path(out_root or ROOT / "reports" / "results" / model_name); out.mkdir(parents=True, exist_ok=True)
    sizes, tr, va = learning_curve(estimator, X, y, groups=groups, cv=get_cv(), scoring="f1_macro",
                                   train_sizes=np.linspace(0.1, 1.0, 8), n_jobs=-1, shuffle=True,
                                   random_state=SEED)
    df = pd.DataFrame({"train_size": sizes, "train_mean": tr.mean(1), "train_std": tr.std(1),
                       "val_mean": va.mean(1), "val_std": va.std(1)})
    df.to_csv(out / "learning_curve.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 5))
    for m, s, lab in [("train_mean", "train_std", "Training"), ("val_mean", "val_std", "Validation (CV)")]:
        ax.plot(df.train_size, df[m], marker="o", label=lab)
        ax.fill_between(df.train_size, df[m] - df[s], df[m] + df[s], alpha=0.2)
    ax.set_xlabel("Training rows"); ax.set_ylabel("Macro F1"); ax.set_xlim(left=0); ax.set_ylim(0, 1.02); ax.grid(alpha=0.3)
    ax.set_title(f"{model_name} learning curve"); ax.legend(); fig.tight_layout()
    fig.savefig(out / "learning_curve.png", dpi=150); plt.close(fig)
    return df

def plot_validation_curve(model_name, estimator, X, y, groups, param_name, param_range, log_x=False, out_root=None):
    out = Path(out_root or ROOT / "reports" / "results" / model_name); out.mkdir(parents=True, exist_ok=True)
    tr, va = validation_curve(estimator, X, y, groups=groups, param_name=param_name, param_range=param_range,
                              cv=get_cv(), scoring="f1_macro", n_jobs=-1)
    short = param_name.split("__")[-1]
    df = pd.DataFrame({short: [str(p) for p in param_range], "train_mean": tr.mean(1), "train_std": tr.std(1),
                       "val_mean": va.mean(1), "val_std": va.std(1)})
    df.to_csv(out / f"validation_curve_{short}.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 5)); x = np.arange(len(param_range)) if not log_x else param_range
    ax.plot(x, df.train_mean, marker="o", label="Training"); ax.plot(x, df.val_mean, marker="o", label="Validation (CV)")
    ax.fill_between(x, df.val_mean - df.val_std, df.val_mean + df.val_std, alpha=0.2)
    if log_x: ax.set_xscale("log")
    else: ax.set_xticks(x, df[short], rotation=45)
    ax.set_xlabel(short); ax.set_ylabel("Macro F1"); ax.grid(alpha=0.3); ax.legend()
    ax.set_title(f"{model_name} validation curve: {short}"); fig.tight_layout()
    fig.savefig(out / f"validation_curve_{short}.png", dpi=150); plt.close(fig)
    return df
