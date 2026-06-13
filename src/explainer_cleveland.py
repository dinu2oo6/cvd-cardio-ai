"""
explainer_cleveland.py — SHAP explainability for Cleveland+Statlog CNN ensemble.

Generates:
  - SHAP summary bar + beeswarm plots (cleveland_shap_*.png)
  - 3 waterfall plots per risk level
  - shap_values.npz consumed by llm_explainer_cleveland.py
"""

import numpy as np
import torch
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from feature_engineering_cleveland import FEATURE_COLS_CLEVELAND
from model import CVDModel

BASE_DIR    = Path(__file__).resolve().parent.parent
WEIGHTS_DIR = BASE_DIR / "outputs" / "model_weights"
PLOTS_DIR   = BASE_DIR / "outputs" / "plots"
REPORTS_DIR = BASE_DIR / "outputs" / "reports"
WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

DEVICE    = torch.device("cpu")   # MPS segfaults on Apple Silicon
N_FOLDS   = 10
BG_SIZE   = 50    # small dataset: 114 test samples
SHAP_SIZE = 100


def load_cleveland_ensemble():
    models = []
    for fold in range(1, N_FOLDS + 1):
        wpath = WEIGHTS_DIR / f"cleveland_cnn_fold{fold}.pt"
        if not wpath.exists():
            print(f"  [warn] {wpath} not found, skipping.")
            continue
        m = CVDModel(num_features=len(FEATURE_COLS_CLEVELAND), dropout=0.0).to(DEVICE)
        m.load_state_dict(torch.load(wpath, map_location=DEVICE))
        m.eval()
        models.append(m)

    if not models:
        raise FileNotFoundError("No cleveland_cnn_fold*.pt weights found. Run train_cleveland.py first.")

    @torch.no_grad()
    def predict_fn(X: np.ndarray) -> np.ndarray:
        Xt = torch.tensor(X, dtype=torch.float32).unsqueeze(1).to(DEVICE)
        all_probs = []
        for m in models:
            all_probs.append(m(Xt).cpu().numpy())
        return np.mean(all_probs, axis=0).flatten()

    return predict_fn


def run_explainer_cleveland():
    # Prefer the eval copy; fall back to the weights-dir test set
    X_path = REPORTS_DIR / "cleveland_X_test_eval.npy"
    if not X_path.exists():
        X_path = WEIGHTS_DIR / "cleveland_X_test.npy"
    p_path = REPORTS_DIR / "cleveland_test_probs.npy"
    if not X_path.exists():
        raise FileNotFoundError("Run evaluate_cleveland.py first to generate cleveland_X_test.npy")

    X_test  = np.load(X_path).astype(np.float32)
    y_probs = np.load(p_path)
    print(f"Cleveland SHAP: {len(X_test)} test samples, {len(FEATURE_COLS_CLEVELAND)} features")

    rng = np.random.default_rng(42)

    bg_idx = rng.choice(len(X_test), min(BG_SIZE, len(X_test)), replace=False)
    X_bg   = X_test[bg_idx]

    high_idx = np.where(y_probs >= 0.65)[0]
    mid_idx  = np.where((y_probs >= 0.40) & (y_probs < 0.65))[0]
    low_idx  = np.where(y_probs < 0.40)[0]

    n_each = SHAP_SIZE // 3
    sel = np.concatenate([
        rng.choice(high_idx, min(n_each, len(high_idx)), replace=False) if len(high_idx) > 0 else np.array([], int),
        rng.choice(mid_idx,  min(n_each, len(mid_idx)),  replace=False) if len(mid_idx)  > 0 else np.array([], int),
        rng.choice(low_idx,  min(SHAP_SIZE - 2*n_each, len(low_idx)), replace=False) if len(low_idx) > 0 else np.array([], int),
    ]).astype(int)
    if len(sel) == 0:
        sel = np.arange(min(SHAP_SIZE, len(X_test)))

    X_explain = X_test[sel]
    p_explain = y_probs[sel]

    predict_fn = load_cleveland_ensemble()

    print(f"Computing SHAP values for {len(X_explain)} samples (bg={len(X_bg)})…")
    explainer   = shap.KernelExplainer(predict_fn, X_bg)
    shap_values = explainer.shap_values(X_explain, nsamples=100, silent=False)

    # Summary bar
    try:
        fig, _ = plt.subplots(figsize=(10, 8))
        shap.summary_plot(shap_values, X_explain,
                          feature_names=FEATURE_COLS_CLEVELAND,
                          plot_type="bar", show=False)
        plt.tight_layout()
        plt.savefig(PLOTS_DIR / "cleveland_shap_summary.png", dpi=150)
        plt.close("all")
        print("  Saved cleveland_shap_summary.png")
    except Exception as e:
        print(f"  [warn] summary bar plot failed: {e}")
        plt.close("all")

    # Beeswarm
    try:
        shap.summary_plot(shap_values, X_explain,
                          feature_names=FEATURE_COLS_CLEVELAND, show=False)
        plt.tight_layout()
        plt.savefig(PLOTS_DIR / "cleveland_shap_beeswarm.png", dpi=150)
        plt.close("all")
        print("  Saved cleveland_shap_beeswarm.png")
    except Exception as e:
        print(f"  [warn] beeswarm plot failed: {e}")
        plt.close("all")

    mean_abs = np.abs(shap_values).mean(axis=0)
    top5_idx = np.argsort(mean_abs)[::-1][:5]
    print("\nTop 5 features by mean |SHAP|:")
    for rank, i in enumerate(top5_idx, 1):
        print(f"  {rank}. {FEATURE_COLS_CLEVELAND[i]:<25} mean|SHAP| = {mean_abs[i]:.5f}")

    # Waterfall plots
    high_mask = p_explain >= 0.65
    mid_mask  = (p_explain >= 0.40) & (p_explain < 0.65)
    low_mask  = p_explain < 0.40

    def best_idx(mask):
        idxs = np.where(mask)[0]
        if len(idxs) == 0:
            return 0
        mid_p = np.median(p_explain[idxs])
        return idxs[np.argmin(np.abs(p_explain[idxs] - mid_p))]

    base_val = float(explainer.expected_value
                     if np.isscalar(explainer.expected_value)
                     else explainer.expected_value[0])

    for (idx, label, num) in [
        (best_idx(high_mask), "high",   1),
        (best_idx(mid_mask),  "medium", 2),
        (best_idx(low_mask),  "low",    3),
    ]:
        try:
            sv  = shap_values[idx]
            exp = shap.Explanation(
                values        = sv,
                base_values   = base_val,
                data          = X_explain[idx],
                feature_names = FEATURE_COLS_CLEVELAND,
            )
            shap.waterfall_plot(exp, max_display=15, show=False)
            plt.title(f"Cleveland SHAP Waterfall — {label.upper()} risk  (p={p_explain[idx]:.2f})")
            plt.tight_layout()
            plt.savefig(PLOTS_DIR / f"cleveland_shap_waterfall_{num}.png", dpi=150)
            plt.close("all")
            print(f"  Saved cleveland_shap_waterfall_{num}.png  ({label} risk)")
        except Exception as e:
            print(f"  [warn] waterfall {num} failed: {e}")
            plt.close("all")

    np.savez(
        REPORTS_DIR / "shap_values.npz",
        shap_values   = shap_values,
        X_explain     = X_explain,
        p_explain     = p_explain,
        feature_names = np.array(FEATURE_COLS_CLEVELAND),
    )
    print("\nSHAP arrays saved → outputs/reports/shap_values.npz")
    print("Cleveland SHAP explainer complete.")


if __name__ == "__main__":
    run_explainer_cleveland()
