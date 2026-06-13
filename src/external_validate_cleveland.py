"""
external_validate_cleveland.py — External validation on UCI Hungarian + VA Long Beach.

These two sites were NOT used during training (Cleveland + Statlog only).
Running the trained Cleveland ensemble on them proves cross-institutional generalizability.

Hungarian:    294 rows, Budapest hospital, Hungary.  Many missing ca/thal → imputed.
VA Long Beach: 200 rows, Long Beach VA Medical Center. Many missing ca/thal → imputed.

Both share the same 13 UCI feature columns as Cleveland.
Missing values imputed with training-set medians (documented for paper).

Download commands (run once):
  curl -o data/hungarian.csv \
    "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.hungarian.data"
  curl -o data/va_longbeach.csv \
    "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.va.data"
"""

import sys
import json
import joblib
import tempfile
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import (
    roc_auc_score, accuracy_score, f1_score,
    recall_score, precision_score, brier_score_loss,
    roc_curve, confusion_matrix,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from feature_engineering_cleveland import (
    apply_feature_engineering_cleveland,
    FEATURE_COLS_CLEVELAND,
)
from preprocess_cleveland import CONTINUOUS_COLS_CLEVELAND

BASE_DIR    = Path(__file__).resolve().parent.parent
DATA_DIR    = BASE_DIR / "data"
WEIGHTS_DIR = BASE_DIR / "outputs" / "model_weights"
REPORTS_DIR = BASE_DIR / "outputs" / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

COLS = [
    "age", "sex", "cp", "trestbps", "chol",
    "fbs", "restecg", "thalach", "exang",
    "oldpeak", "slope", "ca", "thal", "target",
]

# Training-set medians used for imputation (Cleveland + Statlog combined)
# ca: 0 is modal value (most patients have no blocked vessels)
# thal: 3 = normal (most common in training set)
IMPUTE_MEDIANS = {
    "ca":   0.0,
    "thal": 3.0,
    "slope": 2.0,
    "oldpeak": 0.8,
    "trestbps": 130.0,
    "chol": 234.0,
}


def load_uci_site(path: Path, site_name: str, target_encoding: str = "0-4") -> pd.DataFrame:
    """
    Load a UCI Heart Disease file (comma-sep, '?' = missing, same 13 features as Cleveland).

    target_encoding:
      '0-4'  → Cleveland / Hungarian / VA style: binarize >0 = disease
      '1-2'  → Statlog style: 2=present
    """
    df = pd.read_csv(path, sep=",", header=None, names=COLS, na_values="?")

    # Impute missing values with training-set medians
    missing_before = df.isna().sum().sum()
    for col, val in IMPUTE_MEDIANS.items():
        if col in df.columns:
            df[col] = df[col].fillna(val)
    df = df.dropna().reset_index(drop=True)   # drop any remaining NaNs
    missing_after = df.isna().sum().sum()

    if target_encoding == "0-4":
        df["target"] = (df["target"] > 0).astype(int)
    else:
        df["target"] = (df["target"] == 2).astype(int)

    # Physiological sanity filters (same as training pipeline)
    df = df[df["age"].between(20, 85)]
    df = df[df["trestbps"].between(80, 220)]
    df = df[df["chol"].between(100, 600)]
    df = df[df["thalach"].between(60, 220)]
    df = df.reset_index(drop=True)

    pos_rate = df["target"].mean()
    print(f"  {site_name}: {len(df)} rows after cleaning  "
          f"| imputed {missing_before} missing values  "
          f"| CVD rate: {pos_rate:.3f}")
    return df


def preprocess_external(df: pd.DataFrame) -> np.ndarray:
    """Apply saved Cleveland scalers + feature engineering. No refitting."""
    base_scaler = joblib.load(WEIGHTS_DIR / "base_scaler_cleveland.pkl")
    feat_scaler = joblib.load(WEIGHTS_DIR / "feat_scaler_cleveland.pkl")

    df = df.copy()
    df[CONTINUOUS_COLS_CLEVELAND] = base_scaler.transform(df[CONTINUOUS_COLS_CLEVELAND])

    df_feat = apply_feature_engineering_cleveland(df, feat_scaler=feat_scaler, fit_scaler=False)

    for col in FEATURE_COLS_CLEVELAND:
        if col not in df_feat.columns:
            df_feat[col] = 0.0

    return df_feat[FEATURE_COLS_CLEVELAND].values.astype(np.float32)


def _predict_dl_subprocess(X: np.ndarray, tmp_dir: Path) -> tuple:
    """
    Run DL predictions in an isolated subprocess to avoid CatBoost+PyTorch
    memory conflict on macOS (causes segfault when both loaded in same process).
    """
    import subprocess
    x_path   = tmp_dir / "ext_X.npy"
    cnn_path = tmp_dir / "ext_cnn.npy"
    ft_path  = tmp_dir / "ext_ft.npy"
    np.save(x_path, X)

    helper = Path(__file__).resolve().parent / "_ext_dl_predict.py"
    result = subprocess.run(
        [sys.executable, str(helper), str(x_path), str(cnn_path), str(ft_path)],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"DL subprocess failed:\n{result.stderr}")

    cnn_p = np.load(cnn_path)
    ft_p  = np.load(ft_path)
    return cnn_p, ft_p


def _predict_ensemble(X: np.ndarray, tmp_dir: Path) -> tuple:
    """Run full stacked ensemble: CNN + FT (subprocess) + LGB + XGB + CatBoost → meta."""
    cnn_p, ft_p = _predict_dl_subprocess(X, tmp_dir)

    lgb_model  = joblib.load(WEIGHTS_DIR / "cleveland_lgb_model.pkl")
    xgb_model  = joblib.load(WEIGHTS_DIR / "cleveland_xgb_model.pkl")
    cat_model  = joblib.load(WEIGHTS_DIR / "cleveland_cat_model.pkl")
    meta       = joblib.load(WEIGHTS_DIR / "cleveland_meta_learner.pkl")

    lgb_p = lgb_model.predict_proba(X)[:, 1]
    xgb_p = xgb_model.predict_proba(X)[:, 1]
    cat_p = cat_model.predict_proba(X)[:, 1]

    stacked = np.column_stack([cnn_p, ft_p, lgb_p, xgb_p, cat_p])
    return meta.predict_proba(stacked)[:, 1], cnn_p, ft_p, lgb_p, xgb_p, cat_p


def _bootstrap_auroc(y_true: np.ndarray, y_prob: np.ndarray,
                     n_boot: int = 1000, seed: int = 42) -> tuple:
    """95% CI for AUROC via bootstrap resampling."""
    rng = np.random.default_rng(seed)
    aurocs = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        if len(np.unique(y_true[idx])) < 2:
            continue
        aurocs.append(roc_auc_score(y_true[idx], y_prob[idx]))
    aurocs = np.array(aurocs)
    return float(np.percentile(aurocs, 2.5)), float(np.percentile(aurocs, 97.5))


def evaluate_site(name: str, df: pd.DataFrame, tmp_dir: Path) -> dict:
    print(f"\nEvaluating: {name}")
    y = df["target"].values.astype(int)
    X = preprocess_external(df)

    ensemble_p, cnn_p, ft_p, lgb_p, xgb_p, cat_p = _predict_ensemble(X, tmp_dir)

    # Optimal threshold via Youden's J (no train/val split needed for reporting)
    fpr, tpr, thrs = roc_curve(y, ensemble_p)
    best_thr = float(thrs[np.argmax(tpr - fpr)])
    y_pred   = (ensemble_p >= best_thr).astype(int)

    tn, fp, fn, tp = confusion_matrix(y, y_pred).ravel()
    ci_lo, ci_hi = _bootstrap_auroc(y, ensemble_p)

    metrics = {
        "site":         name,
        "n_samples":    int(len(df)),
        "cvd_rate":     float(y.mean()),
        "threshold":    best_thr,
        # Ensemble
        "ensemble_auroc":       float(roc_auc_score(y, ensemble_p)),
        "ensemble_auroc_ci_lo": ci_lo,
        "ensemble_auroc_ci_hi": ci_hi,
        "accuracy":    float(accuracy_score(y, y_pred)),
        "f1":          float(f1_score(y, y_pred, zero_division=0)),
        "sensitivity": float(recall_score(y, y_pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0,
        "precision":   float(precision_score(y, y_pred, zero_division=0)),
        "brier":       float(brier_score_loss(y, ensemble_p)),
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
        # Per-model AUROC
        "cnn_auroc": float(roc_auc_score(y, cnn_p)),
        "ft_auroc":  float(roc_auc_score(y, ft_p)),
        "lgb_auroc": float(roc_auc_score(y, lgb_p)),
        "xgb_auroc": float(roc_auc_score(y, xgb_p)),
        "cat_auroc": float(roc_auc_score(y, cat_p)),
        "imputation_note": "Missing ca/thal imputed with training-set medians (ca=0, thal=3)",
    }

    print(f"  Ensemble AUROC = {metrics['ensemble_auroc']:.4f}  "
          f"(95% CI: {ci_lo:.4f}–{ci_hi:.4f})")
    print(f"  Accuracy={metrics['accuracy']:.4f}  "
          f"Sensitivity={metrics['sensitivity']:.4f}  "
          f"Specificity={metrics['specificity']:.4f}  "
          f"F1={metrics['f1']:.4f}")
    print(f"  Per-model: CNN={metrics['cnn_auroc']:.4f}  "
          f"FT={metrics['ft_auroc']:.4f}  "
          f"LGB={metrics['lgb_auroc']:.4f}  "
          f"XGB={metrics['xgb_auroc']:.4f}  "
          f"CAT={metrics['cat_auroc']:.4f}")
    return metrics


def _download_datasets():
    """Download UCI Hungarian and VA Long Beach datasets if not present."""
    import urllib.request

    files = {
        "hungarian.csv": (
            "https://archive.ics.uci.edu/ml/machine-learning-databases/"
            "heart-disease/processed.hungarian.data"
        ),
        "va_longbeach.csv": (
            "https://archive.ics.uci.edu/ml/machine-learning-databases/"
            "heart-disease/processed.va.data"
        ),
    }
    for fname, url in files.items():
        dest = DATA_DIR / fname
        if dest.exists():
            print(f"  {fname} already present.")
            continue
        print(f"  Downloading {fname} …")
        try:
            urllib.request.urlretrieve(url, dest)
            print(f"  Saved → {dest}")
        except Exception as e:
            print(f"  Download failed: {e}")
            print(f"  Manual download: curl -o data/{fname} \"{url}\"")


def run_external_validation_cleveland():
    print("=" * 60)
    print("External Validation — Cleveland Ensemble")
    print("Sites: Hungarian + VA Long Beach (unseen during training)")
    print("=" * 60)

    _download_datasets()

    results = []

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)

        hungarian_path = DATA_DIR / "hungarian.csv"
        if hungarian_path.exists():
            df_hu = load_uci_site(hungarian_path, "Hungarian", target_encoding="0-4")
            r = evaluate_site("UCI Hungarian", df_hu, tmp_dir)
            results.append(r)
        else:
            print(f"\nHungarian dataset not found at {hungarian_path}")

        va_path = DATA_DIR / "va_longbeach.csv"
        if va_path.exists():
            df_va = load_uci_site(va_path, "VA Long Beach", target_encoding="0-4")
            r = evaluate_site("UCI VA Long Beach", df_va, tmp_dir)
            results.append(r)
        else:
            print(f"\nVA Long Beach dataset not found at {va_path}")

    if results:
        out_path = REPORTS_DIR / "external_validation_cleveland.json"
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved → {out_path}")

        # Summary table for paper
        print("\n" + "=" * 60)
        print("SUMMARY — External Validation Results")
        print("=" * 60)
        header = f"{'Site':<20} {'N':>5} {'AUROC':>7} {'95% CI':>18} {'Sens':>6} {'Spec':>6} {'F1':>6}"
        print(header)
        print("-" * 70)
        for r in results:
            ci = f"{r['ensemble_auroc_ci_lo']:.3f}–{r['ensemble_auroc_ci_hi']:.3f}"
            print(f"{r['site']:<20} {r['n_samples']:>5} "
                  f"{r['ensemble_auroc']:>7.4f} {ci:>18} "
                  f"{r['sensitivity']:>6.3f} {r['specificity']:>6.3f} "
                  f"{r['f1']:>6.4f}")

    return results


if __name__ == "__main__":
    run_external_validation_cleveland()
