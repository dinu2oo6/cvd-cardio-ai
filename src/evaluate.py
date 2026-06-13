"""
evaluate.py — Full stacked ensemble evaluation with:
  - Bootstrap 95% CIs on all metrics
  - Calibration curve + ECE (Expected Calibration Error)
  - Brier score
  - Youden-J optimal threshold with cost-sensitive override
  - All 5 model component AUROCs reported
"""

import numpy as np
import pandas as pd
import torch
import joblib
import json
from pathlib import Path
from scipy import stats

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    cohen_kappa_score, matthews_corrcoef, roc_curve,
    precision_recall_curve, brier_score_loss,
)
from sklearn.calibration import calibration_curve
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))

from preprocess import load_and_clean, normalize_continuous
from feature_engineering import apply_feature_engineering, FEATURE_COLS, TARGET_COL
from model import CVDModel
from ft_transformer import predict_ft_ensemble
from ensemble import predict_ensemble

BASE_DIR    = Path(__file__).resolve().parent.parent
DATA_DIR    = BASE_DIR / "data"
WEIGHTS_DIR = BASE_DIR / "outputs" / "model_weights"
PLOTS_DIR   = BASE_DIR / "outputs" / "plots"
REPORTS_DIR = BASE_DIR / "outputs" / "reports"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def _get_device():
    # MPS (Apple Silicon) causes segfaults during batch inference — use CPU for stability
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")

DEVICE  = _get_device()
N_FOLDS = 5


# ── inference ─────────────────────────────────────────────────────────────────

@torch.no_grad()
def predict_cnn_ensemble(X: np.ndarray, num_features: int) -> np.ndarray:
    Xt = torch.tensor(X, dtype=torch.float32).unsqueeze(1).to(DEVICE)
    all_probs = []
    for fold in range(1, N_FOLDS + 1):
        path = WEIGHTS_DIR / f"model_fold{fold}.pt"
        if not path.exists():
            continue
        model = CVDModel(num_features=num_features, dropout=0.0).to(DEVICE)
        model.load_state_dict(torch.load(path, map_location=DEVICE))
        model.eval()
        probs = []
        for i in range(0, len(Xt), 1024):
            probs.append(model(Xt[i:i+1024]).cpu().numpy())
        all_probs.append(np.concatenate(probs))
    return np.mean(all_probs, axis=0)


# ── threshold selection ───────────────────────────────────────────────────────

def find_best_threshold(y_true, y_prob, cost_fn_weight: float = 1.5):
    """
    Youden's J with cost-sensitive adjustment.
    cost_fn_weight > 1 penalises false negatives more → higher recall.
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    j_scores = tpr * cost_fn_weight - fpr
    best_idx  = np.argmax(j_scores)
    return float(thresholds[best_idx])


# ── bootstrap CIs ─────────────────────────────────────────────────────────────

def bootstrap_metric(y_true, y_prob, metric_fn, n_boot=1000, threshold=0.5):
    """Compute bootstrap 95% CI for a metric."""
    rng    = np.random.RandomState(42)
    scores = []
    for _ in range(n_boot):
        idx = rng.randint(0, len(y_true), len(y_true))
        yt  = y_true[idx]
        yp  = y_prob[idx]
        try:
            if threshold is not None:
                scores.append(metric_fn(yt, (yp >= threshold).astype(int)))
            else:
                scores.append(metric_fn(yt, yp))
        except Exception:
            pass
    return float(np.mean(scores)), float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))


# ── ECE ───────────────────────────────────────────────────────────────────────

def expected_calibration_error(y_true, y_prob, n_bins=10):
    """Expected Calibration Error (lower is better)."""
    bin_edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (y_prob >= bin_edges[i]) & (y_prob < bin_edges[i+1])
        if mask.sum() == 0:
            continue
        acc  = y_true[mask].mean()
        conf = y_prob[mask].mean()
        ece += mask.sum() * abs(acc - conf)
    return ece / len(y_true)


# ── plots ─────────────────────────────────────────────────────────────────────

def save_confusion_matrix(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=["No CVD", "CVD"],
                yticklabels=["No CVD", "CVD"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)


def save_roc_curve(y_true, y_prob, label="Stacked Ensemble"):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(fpr, tpr, lw=2, label=f"{label} (AUROC={auc:.4f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("FPR"); ax.set_ylabel("TPR")
    ax.set_title("ROC Curve"); ax.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "roc_curve.png", dpi=150)
    plt.close(fig)


def save_prc_curve(y_true, y_prob):
    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    ap = average_precision_score(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(rec, prec, lw=2, label=f"AUPRC={ap:.4f}")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve"); ax.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "prc_curve.png", dpi=150)
    plt.close(fig)


def save_calibration_curve(y_true, y_prob):
    """Reliability diagram + ECE annotation."""
    fraction_pos, mean_pred = calibration_curve(y_true, y_prob, n_bins=10)
    ece = expected_calibration_error(y_true, y_prob)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(mean_pred, fraction_pos, "s-", label="CardioSense AI", color="royalblue")
    ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Fraction of positives")
    ax.set_title(f"Calibration Curve  (ECE={ece:.4f})")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "calibration_curve.png", dpi=150)
    plt.close(fig)
    return ece


def save_model_comparison_bar(component_aurocs: dict):
    """Bar chart comparing AUROC of each ensemble component."""
    fig, ax = plt.subplots(figsize=(8, 5))
    names  = list(component_aurocs.keys())
    values = list(component_aurocs.values())
    colors = ["#4C72B0", "#55A868", "#C44E52", "#8172B2", "#937860", "#DA8BC3"]
    bars   = ax.bar(names, values, color=colors[:len(names)])
    ax.bar_label(bars, fmt="%.4f", padding=3)
    ax.set_ylim(0.7, 1.0)
    ax.set_ylabel("AUROC")
    ax.set_title("AUROC per Ensemble Component")
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "model_comparison.png", dpi=150)
    plt.close(fig)


# ── main evaluation ───────────────────────────────────────────────────────────

def run_evaluation():
    print("Loading test data …")
    csv_path    = DATA_DIR / "cardio_train.csv"
    df_raw      = load_and_clean(csv_path)
    base_scaler = joblib.load(WEIGHTS_DIR / "base_scaler.pkl")
    df_raw, _   = normalize_continuous(df_raw, scaler=base_scaler, fit=False)
    feat_scaler = joblib.load(WEIGHTS_DIR / "feat_scaler.pkl")
    df_feat     = apply_feature_engineering(df_raw, feat_scaler=feat_scaler, fit_scaler=False)

    # Use the saved holdout set (same split as training, no leakage)
    holdout_X = WEIGHTS_DIR / "X_test_holdout.npy"
    holdout_y = WEIGHTS_DIR / "y_test_holdout.npy"
    if holdout_X.exists():
        X_test = np.load(holdout_X)
        y_test = np.load(holdout_y)
    else:
        from sklearn.model_selection import train_test_split
        X_all = df_feat[FEATURE_COLS].values.astype(np.float32)
        y_all = df_feat[TARGET_COL].values.astype(np.float32)
        _, X_test, _, y_test = train_test_split(
            X_all, y_all, test_size=0.20, stratify=y_all, random_state=42
        )
    num_features = X_test.shape[1]
    print(f"Test set: {X_test.shape}  |  Positive rate: {y_test.mean():.3f}")

    # ── component predictions ─────────────────────────────────────────────────
    print("CNN-BiLSTM ensemble …")
    dl_probs = predict_cnn_ensemble(X_test, num_features)

    print("FT-Transformer ensemble …")
    ft_probs = predict_ft_ensemble(X_test, num_features, DEVICE)

    # Check if stacking ensemble models exist
    meta_path = WEIGHTS_DIR / "meta_learner.pkl"
    if meta_path.exists():
        print("Stacked ensemble …")
        y_prob = predict_ensemble(X_test, dl_probs, ft_probs)
        label  = "Stacked Ensemble"
    else:
        print("Meta-learner not found — using CNN+FT average.")
        y_prob = 0.5 * dl_probs + 0.5 * ft_probs
        label  = "CNN+FT Average"

    # ── threshold & predictions ───────────────────────────────────────────────
    threshold = find_best_threshold(y_test, y_prob, cost_fn_weight=1.5)
    print(f"Optimal threshold (cost-sensitive Youden J): {threshold:.3f}")
    y_pred = (y_prob >= threshold).astype(int)

    # ── metrics ───────────────────────────────────────────────────────────────
    acc   = accuracy_score(y_test, y_pred)
    prec  = precision_score(y_test, y_pred)
    rec   = recall_score(y_test, y_pred)
    f1    = f1_score(y_test, y_pred)
    auroc = roc_auc_score(y_test, y_prob)
    auprc = average_precision_score(y_test, y_prob)
    kappa = cohen_kappa_score(y_test, y_pred)
    mcc   = matthews_corrcoef(y_test, y_pred)
    brier = brier_score_loss(y_test, y_prob)
    ece   = expected_calibration_error(y_test, y_prob)

    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    sens = tp / (tp + fn + 1e-9)
    spec = tn / (tn + fp + 1e-9)

    # ── bootstrap CIs (AUROC + Accuracy) ─────────────────────────────────────
    print("Computing bootstrap CIs …")
    auroc_mean, auroc_lo, auroc_hi = bootstrap_metric(
        y_test, y_prob, roc_auc_score, threshold=None)
    acc_mean, acc_lo, acc_hi = bootstrap_metric(
        y_test, y_prob, accuracy_score, threshold=threshold)
    f1_mean, f1_lo, f1_hi = bootstrap_metric(
        y_test, y_prob, f1_score, threshold=threshold)

    # ── per-component AUROCs ──────────────────────────────────────────────────
    component_aurocs = {
        "CNN-BiLSTM":    float(roc_auc_score(y_test, dl_probs)),
        "FT-Transformer": float(roc_auc_score(y_test, ft_probs)),
    }
    if meta_path.exists():
        lgb_m = joblib.load(WEIGHTS_DIR / "lgb_model.pkl")
        xgb_m = joblib.load(WEIGHTS_DIR / "xgb_model.pkl")
        cat_m = joblib.load(WEIGHTS_DIR / "cat_model.pkl")
        component_aurocs["LightGBM"]  = float(roc_auc_score(y_test, lgb_m.predict_proba(X_test)[:, 1]))
        component_aurocs["XGBoost"]   = float(roc_auc_score(y_test, xgb_m.predict_proba(X_test)[:, 1]))
        component_aurocs["CatBoost"]  = float(roc_auc_score(y_test, cat_m.predict_proba(X_test)[:, 1]))
    component_aurocs[label] = float(auroc)

    lines = [
        "=" * 60,
        "  CardioSense AI v2 — Evaluation Metrics",
        "=" * 60,
        f"  Accuracy         : {acc:.4f}  (95% CI: {acc_lo:.4f}–{acc_hi:.4f})",
        f"  Precision        : {prec:.4f}",
        f"  Recall/Sensitivity: {rec:.4f}",
        f"  F1-Score         : {f1:.4f}  (95% CI: {f1_lo:.4f}–{f1_hi:.4f})",
        f"  Specificity      : {spec:.4f}",
        f"  Cohen's Kappa    : {kappa:.4f}",
        f"  MCC              : {mcc:.4f}",
        f"  AUROC            : {auroc:.4f}  (95% CI: {auroc_lo:.4f}–{auroc_hi:.4f})",
        f"  AUPRC            : {auprc:.4f}",
        f"  Brier Score      : {brier:.4f}  (lower=better)",
        f"  ECE              : {ece:.4f}   (lower=better)",
        f"  Threshold used   : {threshold:.3f}",
        "-" * 60,
        "  Per-Component AUROC:",
    ] + [f"    {k}: {v:.4f}" for k, v in component_aurocs.items()] + ["=" * 60]

    report = "\n".join(lines)
    print(report)
    with open(REPORTS_DIR / "metrics.txt", "w") as f:
        f.write(report + "\n")

    # Save full metrics JSON for ablation study
    metrics_json = {
        "accuracy":   acc,  "accuracy_ci": [acc_lo, acc_hi],
        "precision":  prec, "recall":      rec,
        "f1":         f1,   "f1_ci":       [f1_lo, f1_hi],
        "specificity": spec, "sensitivity": sens,
        "auroc":      auroc, "auroc_ci":   [auroc_lo, auroc_hi],
        "auprc":      auprc,
        "kappa":      kappa, "mcc":        mcc,
        "brier":      brier, "ece":        ece,
        "threshold":  threshold,
        "component_aurocs": component_aurocs,
    }
    with open(REPORTS_DIR / "metrics.json", "w") as f:
        json.dump(metrics_json, f, indent=2)

    # ── plots ─────────────────────────────────────────────────────────────────
    save_confusion_matrix(y_test, y_pred)
    save_roc_curve(y_test, y_prob, label)
    save_prc_curve(y_test, y_prob)
    save_calibration_curve(y_test, y_prob)
    save_model_comparison_bar(component_aurocs)

    np.save(REPORTS_DIR / "test_probs.npy",  y_prob)
    np.save(REPORTS_DIR / "test_labels.npy", y_test)
    np.save(REPORTS_DIR / "X_test.npy",      X_test)
    np.save(REPORTS_DIR / "dl_probs.npy",    dl_probs)
    np.save(REPORTS_DIR / "ft_probs.npy",    ft_probs)

    print("Evaluation complete.")
    return metrics_json


if __name__ == "__main__":
    run_evaluation()
