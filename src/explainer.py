"""
explainer.py — SHAP-based explainability for the CVD ensemble model.

Generates:
  - SHAP summary bar plot
  - SHAP beeswarm plot
  - 3 waterfall plots (high / medium / low risk)
  - shap_values.npz for llm_explainer.py
"""

import numpy as np
import torch
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from feature_engineering import FEATURE_COLS, TARGET_COL
from model import CVDModel

BASE_DIR    = Path(__file__).resolve().parent.parent
WEIGHTS_DIR = BASE_DIR / "outputs" / "model_weights"
PLOTS_DIR   = BASE_DIR / "outputs" / "plots"
REPORTS_DIR = BASE_DIR / "outputs" / "reports"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

def _get_device():
    if torch.cuda.is_available():   return torch.device("cuda")
    if torch.backends.mps.is_available(): return torch.device("mps")
    return torch.device("cpu")
DEVICE = _get_device()
N_FOLDS   = 5
BG_SIZE   = 200
SHAP_SIZE = 500


# ── model wrapper ─────────────────────────────────────────────────────────────

def load_ensemble_model():
    """Return a forward function that averages all fold models."""
    models = []
    for fold in range(1, N_FOLDS + 1):
        wpath = WEIGHTS_DIR / f"model_fold{fold}.pt"
        if not wpath.exists():
            print(f"  [warn] {wpath} not found, skipping.")
            continue
        num_features = len(FEATURE_COLS)
        m = CVDModel(num_features=num_features, dropout=0.0).to(DEVICE)
        m.load_state_dict(torch.load(wpath, map_location=DEVICE))
        m.eval()
        models.append(m)

    if not models:
        raise FileNotFoundError("No model weights found. Run train.py first.")

    @torch.no_grad()
    def predict_fn(X: np.ndarray) -> np.ndarray:
        """X: (N, num_features) → probs (N,)"""
        Xt = torch.tensor(X, dtype=torch.float32).unsqueeze(1).to(DEVICE)
        all_probs = []
        for m in models:
            p = m(Xt).cpu().numpy()
            all_probs.append(p)
        return np.mean(all_probs, axis=0).flatten()

    return predict_fn


# ── main ──────────────────────────────────────────────────────────────────────

def run_explainer():
    # ── load pre-saved arrays (from evaluate.py) ─────────────────────────────
    X_test_path = REPORTS_DIR / "X_test.npy"
    if not X_test_path.exists():
        raise FileNotFoundError("Run evaluate.py first to generate X_test.npy")

    X_test  = np.load(X_test_path).astype(np.float32)
    y_probs = np.load(REPORTS_DIR / "test_probs.npy")

    rng = np.random.default_rng(42)

    # Background sample
    bg_idx  = rng.choice(len(X_test), BG_SIZE, replace=False)
    X_bg    = X_test[bg_idx]

    # Explanation sample (500) stratified by risk level
    high_idx = np.where(y_probs >= 0.65)[0]
    mid_idx  = np.where((y_probs >= 0.40) & (y_probs < 0.65))[0]
    low_idx  = np.where(y_probs < 0.40)[0]

    n_each   = SHAP_SIZE // 3
    sel      = np.concatenate([
        rng.choice(high_idx, min(n_each, len(high_idx)), replace=False),
        rng.choice(mid_idx,  min(n_each, len(mid_idx)),  replace=False),
        rng.choice(low_idx,  min(SHAP_SIZE - 2 * n_each, len(low_idx)), replace=False),
    ])
    X_explain = X_test[sel]
    p_explain = y_probs[sel]

    # ── SHAP ─────────────────────────────────────────────────────────────────
    predict_fn = load_ensemble_model()

    print("Computing SHAP values, this may take 1-2 minutes…")
    explainer   = shap.KernelExplainer(predict_fn, X_bg)
    shap_values = explainer.shap_values(X_explain, nsamples=100, silent=False)
    # shap_values: (N, num_features)

    # ── summary bar plot ─────────────────────────────────────────────────────
    plt.style.use("seaborn-v0_8")
    fig, ax = plt.subplots(figsize=(10, 7))
    shap.summary_plot(shap_values, X_explain,
                      feature_names=FEATURE_COLS,
                      plot_type="bar",
                      show=False)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "shap_summary.png", dpi=150)
    plt.close("all")
    print("  Saved shap_summary.png")

    # ── beeswarm plot ─────────────────────────────────────────────────────────
    shap.summary_plot(shap_values, X_explain,
                      feature_names=FEATURE_COLS,
                      show=False)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "shap_beeswarm.png", dpi=150)
    plt.close("all")
    print("  Saved shap_beeswarm.png")

    # ── top-5 features ────────────────────────────────────────────────────────
    mean_abs = np.abs(shap_values).mean(axis=0)
    top5_idx = np.argsort(mean_abs)[::-1][:5]
    print("\nTop 5 features by mean |SHAP|:")
    for rank, i in enumerate(top5_idx, 1):
        print(f"  {rank}. {FEATURE_COLS[i]:<20} mean|SHAP| = {mean_abs[i]:.5f}")

    # ── waterfall plots (3 risk levels) ──────────────────────────────────────
    # Pick one representative from each risk group
    high_mask = p_explain >= 0.65
    mid_mask  = (p_explain >= 0.40) & (p_explain < 0.65)
    low_mask  = p_explain < 0.40

    def best_idx(mask):
        idxs = np.where(mask)[0]
        if len(idxs) == 0:
            return 0
        mid_p = np.median(p_explain[idxs])
        return idxs[np.argmin(np.abs(p_explain[idxs] - mid_p))]

    cases = [
        (best_idx(high_mask), "high",   1),
        (best_idx(mid_mask),  "medium", 2),
        (best_idx(low_mask),  "low",    3),
    ]

    base_val = float(explainer.expected_value
                     if np.isscalar(explainer.expected_value)
                     else explainer.expected_value[0])

    for (idx, label, num) in cases:
        sv  = shap_values[idx]
        exp = shap.Explanation(
            values        = sv,
            base_values   = base_val,
            data          = X_explain[idx],
            feature_names = FEATURE_COLS,
        )
        shap.waterfall_plot(exp, max_display=15, show=False)
        plt.title(f"SHAP Waterfall — {label.upper()} risk  (p={p_explain[idx]:.2f})")
        plt.tight_layout()
        plt.savefig(PLOTS_DIR / f"shap_waterfall_{num}.png", dpi=150)
        plt.close("all")
        print(f"  Saved shap_waterfall_{num}.png  ({label} risk, p={p_explain[idx]:.2f})")

    # ── save arrays for llm_explainer ─────────────────────────────────────────
    np.savez(
        REPORTS_DIR / "shap_values.npz",
        shap_values   = shap_values,
        X_explain     = X_explain,
        p_explain     = p_explain,
        feature_names = np.array(FEATURE_COLS),
    )
    print("\nSHAP arrays saved to outputs/reports/shap_values.npz")
    print("Explainer complete.")


if __name__ == "__main__":
    run_explainer()
