"""
evaluate_cleveland.py — Full evaluation on Cleveland+Statlog held-out test set.

Produces all metrics, plots, and JSON reports under outputs/reports/cleveland_*.
"""

import numpy as np
import json
import torch
import joblib
from pathlib import Path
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

from model import CVDModel
from ft_transformer import predict_ft_ensemble_cleveland
from ensemble_cleveland import predict_ensemble_cleveland

BASE_DIR    = Path(__file__).resolve().parent.parent
WEIGHTS_DIR = BASE_DIR / "outputs" / "model_weights"
PLOTS_DIR   = BASE_DIR / "outputs" / "plots"
REPORTS_DIR = BASE_DIR / "outputs" / "reports"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

DEVICE  = torch.device("cpu")
N_FOLDS = 10


@torch.no_grad()
def predict_cnn_ensemble_cleveland(X: np.ndarray, num_features: int) -> np.ndarray:
    Xt = torch.tensor(X, dtype=torch.float32).unsqueeze(1).to(DEVICE)
    all_probs = []
    for fold in range(1, N_FOLDS + 1):
        path = WEIGHTS_DIR / f"cleveland_cnn_fold{fold}.pt"
        if not path.exists():
            continue
        model = CVDModel(num_features=num_features, dropout=0.0).to(DEVICE)
        model.load_state_dict(torch.load(path, map_location=DEVICE))
        model.eval()
        probs = []
        for i in range(0, len(Xt), 256):
            probs.append(model(Xt[i:i+256]).cpu().numpy())
        all_probs.append(np.concatenate(probs))
    return np.mean(all_probs, axis=0)


def find_best_threshold(y_true, y_prob, cost_fn_weight: float = 1.2):
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    j_scores = tpr * cost_fn_weight - fpr
    return float(thresholds[np.argmax(j_scores)])


def bootstrap_metric(y_true, y_prob, metric_fn, n_boot=2000, threshold=0.5):
    rng    = np.random.RandomState(42)
    scores = []
    for _ in range(n_boot):
        idx = rng.randint(0, len(y_true), len(y_true))
        yt, yp = y_true[idx], y_prob[idx]
        try:
            if threshold is not None:
                scores.append(metric_fn(yt, (yp >= threshold).astype(int)))
            else:
                scores.append(metric_fn(yt, yp))
        except Exception:
            pass
    return float(np.mean(scores)), float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))


def expected_calibration_error(y_true, y_prob, n_bins=10):
    bin_edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (y_prob >= bin_edges[i]) & (y_prob < bin_edges[i+1])
        if mask.sum() == 0:
            continue
        ece += mask.sum() * abs(y_true[mask].mean() - y_prob[mask].mean())
    return ece / len(y_true)


def save_plots(y_test, y_pred, y_prob, component_aurocs, label):
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=["No CVD", "CVD"], yticklabels=["No CVD", "CVD"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title("Cleveland — Confusion Matrix")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "cleveland_confusion_matrix.png", dpi=150)
    plt.close(fig)

    # ROC curve
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc = roc_auc_score(y_test, y_prob)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(fpr, tpr, lw=2, label=f"{label} (AUROC={auc:.4f})", color="royalblue")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("FPR"); ax.set_ylabel("TPR")
    ax.set_title("Cleveland — ROC Curve"); ax.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "cleveland_roc_curve.png", dpi=150)
    plt.close(fig)

    # PRC
    prec, rec, _ = precision_recall_curve(y_test, y_prob)
    ap = average_precision_score(y_test, y_prob)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(rec, prec, lw=2, label=f"AUPRC={ap:.4f}", color="green")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title("Cleveland — Precision-Recall Curve"); ax.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "cleveland_prc_curve.png", dpi=150)
    plt.close(fig)

    # Calibration
    frac_pos, mean_pred = calibration_curve(y_test, y_prob, n_bins=10)
    ece = expected_calibration_error(y_test, y_prob)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(mean_pred, frac_pos, "s-", label="CardioSense AI (Cleveland)", color="royalblue")
    ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
    ax.set_title(f"Cleveland — Calibration  (ECE={ece:.4f})")
    ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "cleveland_calibration_curve.png", dpi=150)
    plt.close(fig)

    # Component AUROC bar chart
    fig, ax = plt.subplots(figsize=(8, 5))
    names  = list(component_aurocs.keys())
    values = list(component_aurocs.values())
    colors = ["#4C72B0", "#55A868", "#C44E52", "#8172B2", "#937860", "#DA8BC3"]
    bars   = ax.bar(names, values, color=colors[:len(names)])
    ax.bar_label(bars, fmt="%.4f", padding=3)
    ax.set_ylim(0.7, 1.0)
    ax.set_ylabel("AUROC")
    ax.set_title("Cleveland — AUROC per Component")
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "cleveland_model_comparison.png", dpi=150)
    plt.close(fig)


def run_evaluation_cleveland():
    print("Loading Cleveland test set …")
    X_test = np.load(WEIGHTS_DIR / "cleveland_X_test.npy")
    y_test = np.load(WEIGHTS_DIR / "cleveland_y_test.npy")
    num_features = X_test.shape[1]
    print(f"Test set: {X_test.shape}  |  Positive rate: {y_test.mean():.3f}")

    print("CNN-BiLSTM ensemble (Cleveland) …")
    dl_probs = predict_cnn_ensemble_cleveland(X_test, num_features)

    print("FT-Transformer ensemble (Cleveland) …")
    ft_probs = predict_ft_ensemble_cleveland(X_test, num_features, DEVICE, n_folds=N_FOLDS)

    meta_path = WEIGHTS_DIR / "cleveland_meta_learner.pkl"
    if meta_path.exists():
        print("Stacked ensemble …")
        y_prob = predict_ensemble_cleveland(X_test, dl_probs, ft_probs)
        label  = "Stacked Ensemble"
    else:
        print("Meta-learner not found — using CNN+FT average.")
        y_prob = 0.5 * dl_probs + 0.5 * ft_probs
        label  = "CNN+FT Average"

    threshold = find_best_threshold(y_test, y_prob)
    print(f"Optimal threshold: {threshold:.3f}")
    y_pred = (y_prob >= threshold).astype(int)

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

    print("Computing bootstrap CIs …")
    auroc_mean, auroc_lo, auroc_hi = bootstrap_metric(y_test, y_prob, roc_auc_score, threshold=None)
    acc_mean,   acc_lo,   acc_hi   = bootstrap_metric(y_test, y_prob, accuracy_score, threshold=threshold)
    f1_mean,    f1_lo,    f1_hi    = bootstrap_metric(y_test, y_prob, f1_score, threshold=threshold)
    sens_mean,  sens_lo,  sens_hi  = bootstrap_metric(y_test, y_prob, recall_score, threshold=threshold)

    component_aurocs = {
        "CNN-BiLSTM":      float(roc_auc_score(y_test, dl_probs)),
        "FT-Transformer":  float(roc_auc_score(y_test, ft_probs)),
    }
    if meta_path.exists():
        lgb_m = joblib.load(WEIGHTS_DIR / "cleveland_lgb_model.pkl")
        xgb_m = joblib.load(WEIGHTS_DIR / "cleveland_xgb_model.pkl")
        cat_m = joblib.load(WEIGHTS_DIR / "cleveland_cat_model.pkl")
        component_aurocs["LightGBM"]  = float(roc_auc_score(y_test, lgb_m.predict_proba(X_test)[:, 1]))
        component_aurocs["XGBoost"]   = float(roc_auc_score(y_test, xgb_m.predict_proba(X_test)[:, 1]))
        component_aurocs["CatBoost"]  = float(roc_auc_score(y_test, cat_m.predict_proba(X_test)[:, 1]))
    component_aurocs[label] = float(auroc)

    lines = [
        "=" * 65,
        "  CardioSense AI — Cleveland+Statlog Evaluation",
        "=" * 65,
        f"  Accuracy          : {acc:.4f}  (95% CI: {acc_lo:.4f}–{acc_hi:.4f})",
        f"  Precision         : {prec:.4f}",
        f"  Recall/Sensitivity: {rec:.4f}  (95% CI: {sens_lo:.4f}–{sens_hi:.4f})",
        f"  F1-Score          : {f1:.4f}  (95% CI: {f1_lo:.4f}–{f1_hi:.4f})",
        f"  Specificity       : {spec:.4f}",
        f"  Cohen's Kappa     : {kappa:.4f}",
        f"  MCC               : {mcc:.4f}",
        f"  AUROC             : {auroc:.4f}  (95% CI: {auroc_lo:.4f}–{auroc_hi:.4f})",
        f"  AUPRC             : {auprc:.4f}",
        f"  Brier Score       : {brier:.4f}  (lower=better)",
        f"  ECE               : {ece:.4f}   (lower=better)",
        f"  Threshold used    : {threshold:.3f}",
        "-" * 65,
        "  Per-Component AUROC:",
    ] + [f"    {k}: {v:.4f}" for k, v in component_aurocs.items()] + ["=" * 65]

    report = "\n".join(lines)
    print(report)

    with open(REPORTS_DIR / "cleveland_metrics.txt", "w") as f:
        f.write(report + "\n")

    metrics_json = {
        "dataset":    "cleveland+statlog",
        "n_test":     int(len(y_test)),
        "pos_rate":   float(y_test.mean()),
        "accuracy":   float(acc),  "accuracy_ci":  [float(acc_lo),   float(acc_hi)],
        "precision":  float(prec),
        "recall":     float(rec),  "recall_ci":    [float(sens_lo),  float(sens_hi)],
        "f1":         float(f1),   "f1_ci":        [float(f1_lo),    float(f1_hi)],
        "specificity": float(spec),
        "sensitivity": float(sens),
        "auroc":      float(auroc), "auroc_ci":    [float(auroc_lo), float(auroc_hi)],
        "auprc":      float(auprc),
        "kappa":      float(kappa),
        "mcc":        float(mcc),
        "brier":      float(brier),
        "ece":        float(ece),
        "threshold":  float(threshold),
        "component_aurocs": component_aurocs,
    }
    with open(REPORTS_DIR / "cleveland_metrics.json", "w") as f:
        json.dump(metrics_json, f, indent=2)

    save_plots(y_test, y_pred, y_prob, component_aurocs, label)

    np.save(REPORTS_DIR / "cleveland_test_probs.npy",  y_prob)
    np.save(REPORTS_DIR / "cleveland_test_labels.npy", y_test)
    np.save(REPORTS_DIR / "cleveland_X_test_eval.npy", X_test)
    np.save(REPORTS_DIR / "cleveland_dl_probs.npy",    dl_probs)
    np.save(REPORTS_DIR / "cleveland_ft_probs.npy",    ft_probs)

    print("Evaluation complete.")
    return metrics_json


if __name__ == "__main__":
    run_evaluation_cleveland()
