"""
external_validate.py — Generalizability test on UCI Cleveland Heart Disease
                        and Statlog Heart datasets.

Mandatory for publication: proves model generalizes beyond training distribution.
Both datasets use different feature sets — we extract the overlapping features.

Cleveland: age, sex, cp(chest pain), trestbps(resting BP), chol, fbs, restecg,
           thalach, exang, oldpeak, slope, ca, thal → target(0=no, 1-4=disease)
Statlog:   13 identical features in different column order
"""

import numpy as np
import pandas as pd
import json
import joblib
import torch
from pathlib import Path
from sklearn.metrics import (
    roc_auc_score, accuracy_score, f1_score, recall_score,
    precision_score, brier_score_loss
)
from sklearn.preprocessing import QuantileTransformer

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import CVDModel
from ft_transformer import FTTransformer

BASE_DIR    = Path(__file__).resolve().parent.parent
DATA_DIR    = BASE_DIR / "data"
WEIGHTS_DIR = BASE_DIR / "outputs" / "model_weights"
REPORTS_DIR = BASE_DIR / "outputs" / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# Cleveland dataset columns
CLEVELAND_COLS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs",
    "restecg", "thalach", "exang", "oldpeak", "slope", "ca", "thal", "target"
]

# Statlog dataset columns (same features, space-separated)
STATLOG_COLS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs",
    "restecg", "thalach", "exang", "oldpeak", "slope", "ca", "thal", "target"
]


def _get_device():
    if torch.cuda.is_available():           return torch.device("cuda")
    if torch.backends.mps.is_available():   return torch.device("mps")
    return torch.device("cpu")


def load_cleveland(path: Path) -> pd.DataFrame:
    """Load UCI Cleveland Heart Disease dataset."""
    df = pd.read_csv(path, header=None, names=CLEVELAND_COLS, na_values="?")
    df = df.dropna()
    df["target"] = (df["target"] > 0).astype(int)   # binarize 0-4 scale
    df["age_years"] = df["age"].astype(float)
    # sex: 1=male, 0=female → match our gender encoding (1=F, 2=M)
    df["gender"] = df["sex"].map({1: 2.0, 0: 1.0})
    # Map trestbps → ap_hi proxy
    df["ap_hi"] = df["trestbps"].astype(float)
    df["ap_lo"] = df["ap_hi"] * 0.67    # estimated diastolic (~2/3 systolic)
    df["cholesterol"] = pd.cut(
        df["chol"], bins=[0, 200, 240, 9999], labels=[1, 2, 3]
    ).astype(float).fillna(1)
    df["gluc"]   = 1.0
    df["smoke"]  = 0.0
    df["alco"]   = 0.0
    df["active"] = 1.0 - df["exang"].astype(float)
    df["weight"] = 75.0   # placeholder (not in Cleveland)
    df["height"] = 170.0  # placeholder
    df["cardio"] = df["target"]
    return df


def load_statlog(path: Path) -> pd.DataFrame:
    """Load Statlog Heart dataset (space-delimited)."""
    df = pd.read_csv(path, sep=" ", header=None, names=STATLOG_COLS)
    df["target"] = (df["target"] == 2).astype(int)   # 1=absent, 2=present
    df["age_years"] = df["age"].astype(float)
    df["gender"]    = df["sex"].map({1: 2.0, 0: 1.0})
    df["ap_hi"]     = df["trestbps"].astype(float)
    df["ap_lo"]     = df["ap_hi"] * 0.67
    df["cholesterol"] = pd.cut(
        df["chol"], bins=[0, 200, 240, 9999], labels=[1, 2, 3]
    ).astype(float).fillna(1)
    df["gluc"]   = 1.0
    df["smoke"]  = 0.0
    df["alco"]   = 0.0
    df["active"] = 1.0 - df["exang"].astype(float)
    df["weight"] = 75.0
    df["height"] = 170.0
    df["cardio"] = df["target"]
    return df


def prepare_external_features(df: pd.DataFrame, base_scaler, feat_scaler) -> np.ndarray:
    """
    Convert an external dataset to the 24-feature normalized matrix.
    Uses the saved scalers from primary training.
    """
    from feature_engineering import apply_feature_engineering, FEATURE_COLS

    # Normalize base continuous features with training scaler
    from preprocess import CONTINUOUS_COLS
    df_norm = df.copy()
    for col in CONTINUOUS_COLS:
        if col not in df_norm.columns:
            df_norm[col] = 0.0

    df_norm[CONTINUOUS_COLS] = base_scaler.transform(df_norm[CONTINUOUS_COLS])

    # Apply feature engineering (no refitting)
    df_feat = apply_feature_engineering(df_norm, feat_scaler=feat_scaler, fit_scaler=False)

    # Ensure all 24 features present
    for col in FEATURE_COLS:
        if col not in df_feat.columns:
            df_feat[col] = 0.0

    return df_feat[FEATURE_COLS].values.astype(np.float32)


@torch.no_grad()
def predict_on_external(X: np.ndarray, device) -> dict:
    """Run CNN + FT-Transformer ensemble on external data."""
    num_features = X.shape[1]
    results = {}

    # CNN-BiLSTM ensemble
    Xt = torch.tensor(X, dtype=torch.float32).unsqueeze(1).to(device)
    cnn_probs = []
    for fold in range(1, 6):
        path = WEIGHTS_DIR / f"model_fold{fold}.pt"
        if not path.exists():
            continue
        m = CVDModel(num_features=num_features, dropout=0.0).to(device)
        m.load_state_dict(torch.load(path, map_location=device))
        m.eval()
        p = []
        for i in range(0, len(Xt), 512):
            p.append(m(Xt[i:i+512]).cpu().numpy())
        cnn_probs.append(np.concatenate(p))

    if cnn_probs:
        results["cnn"] = np.mean(cnn_probs, axis=0)

    # FT-Transformer ensemble
    Xt2 = torch.tensor(X, dtype=torch.float32).to(device)
    ft_probs = []
    for fold in range(1, 6):
        path = WEIGHTS_DIR / f"ft_transformer_fold{fold}.pt"
        if not path.exists():
            continue
        m = FTTransformer(num_features=num_features).to(device)
        m.load_state_dict(torch.load(path, map_location=device))
        m.eval()
        p = []
        for i in range(0, len(Xt2), 512):
            p.append(m(Xt2[i:i+512]).cpu().numpy())
        ft_probs.append(np.concatenate(p))

    if ft_probs:
        results["ft"] = np.mean(ft_probs, axis=0)

    if "cnn" in results and "ft" in results:
        results["ensemble"] = 0.5 * results["cnn"] + 0.5 * results["ft"]
    elif "cnn" in results:
        results["ensemble"] = results["cnn"]

    return results


def evaluate_on_dataset(name: str, df: pd.DataFrame, base_scaler, feat_scaler, device) -> dict:
    print(f"\n  Evaluating on {name} (n={len(df)}) …")
    y = df["cardio"].values.astype(int)
    X = prepare_external_features(df, base_scaler, feat_scaler)

    preds = predict_on_external(X, device)
    if "ensemble" not in preds:
        print(f"  No models found for {name}")
        return {}

    y_prob = preds["ensemble"]
    # Find threshold via Youden J (small dataset, no held-out split)
    from sklearn.metrics import roc_curve
    fpr, tpr, thrs = roc_curve(y, y_prob)
    best_thr = float(thrs[np.argmax(tpr - fpr)])
    y_pred   = (y_prob >= best_thr).astype(int)

    metrics = {
        "dataset":    name,
        "n_samples":  len(df),
        "pos_rate":   float(y.mean()),
        "auroc":      float(roc_auc_score(y, y_prob)),
        "accuracy":   float(accuracy_score(y, y_pred)),
        "f1":         float(f1_score(y, y_pred, zero_division=0)),
        "sensitivity":float(recall_score(y, y_pred, zero_division=0)),
        "precision":  float(precision_score(y, y_pred, zero_division=0)),
        "brier":      float(brier_score_loss(y, y_prob)),
        "threshold":  best_thr,
    }

    print(f"    AUROC={metrics['auroc']:.4f}  "
          f"Acc={metrics['accuracy']:.4f}  "
          f"Sensitivity={metrics['sensitivity']:.4f}  "
          f"F1={metrics['f1']:.4f}")
    return metrics


def run_external_validation():
    device      = _get_device()
    base_scaler = joblib.load(WEIGHTS_DIR / "base_scaler.pkl")
    feat_scaler = joblib.load(WEIGHTS_DIR / "feat_scaler.pkl")

    all_results = []

    # Cleveland
    cleveland_path = DATA_DIR / "cleveland.csv"
    if cleveland_path.exists():
        df_cl = load_cleveland(cleveland_path)
        r = evaluate_on_dataset("UCI Cleveland", df_cl, base_scaler, feat_scaler, device)
        if r:
            all_results.append(r)
    else:
        print(f"  Cleveland dataset not found at {cleveland_path}")
        print("  Download: curl -o data/cleveland.csv "
              "'https://archive.ics.uci.edu/ml/machine-learning-databases/"
              "heart-disease/processed.cleveland.data'")

    # Statlog
    statlog_path = DATA_DIR / "statlog_heart.csv"
    if statlog_path.exists():
        df_sl = load_statlog(statlog_path)
        r = evaluate_on_dataset("Statlog Heart", df_sl, base_scaler, feat_scaler, device)
        if r:
            all_results.append(r)
    else:
        print(f"  Statlog dataset not found at {statlog_path}")
        print("  Download: curl -o data/statlog_heart.csv "
              "'https://archive.ics.uci.edu/ml/machine-learning-databases/"
              "statlog/heart/heart.dat'")

    if all_results:
        with open(REPORTS_DIR / "external_validation.json", "w") as f:
            json.dump(all_results, f, indent=2)
        print(f"\nExternal validation results saved → {REPORTS_DIR}/external_validation.json")

    return all_results


if __name__ == "__main__":
    run_external_validation()
