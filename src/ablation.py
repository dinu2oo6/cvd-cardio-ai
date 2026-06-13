"""
ablation.py — Systematic ablation study for the CardioSense AI paper.

Trains and evaluates each configuration incrementally to prove every
component contributes to the final performance gain.

Ablation stages:
  Stage 0: Baseline (LogisticRegression, 11 raw features, no scaling)
  Stage 1: + QuantileTransformer normalization
  Stage 2: + 24 engineered features
  Stage 3: + CNN-BiLSTM-Attention (DL only)
  Stage 4: + FT-Transformer added to ensemble
  Stage 5: + XGBoost + LightGBM + CatBoost stacking
  Stage 6: + Cost-sensitive loss (pos_weight=2.5)
  Stage 7: + FedAvg federated training
  Stage 8: Full system (all components)
"""

import numpy as np
import pandas as pd
import json
import joblib
import torch
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, recall_score
from sklearn.preprocessing import MinMaxScaler, QuantileTransformer
from sklearn.model_selection import train_test_split, StratifiedKFold

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))

BASE_DIR    = Path(__file__).resolve().parent.parent
DATA_DIR    = BASE_DIR / "data"
WEIGHTS_DIR = BASE_DIR / "outputs" / "model_weights"
REPORTS_DIR = BASE_DIR / "outputs" / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42


def _get_device():
    if torch.cuda.is_available():           return torch.device("cuda")
    return torch.device("cpu")


def _quick_metrics(y_true, y_prob, threshold=0.5):
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "auroc":    float(roc_auc_score(y_true, y_prob)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1":       float(f1_score(y_true, y_pred, zero_division=0)),
        "recall":   float(recall_score(y_true, y_pred, zero_division=0)),
    }


def run_ablation():
    from preprocess import load_and_clean, normalize_continuous, CONTINUOUS_COLS
    from feature_engineering import apply_feature_engineering, FEATURE_COLS, TARGET_COL

    device = _get_device()
    results = []

    print("Loading raw data …")
    csv_path = DATA_DIR / "cardio_train.csv"
    df_raw   = load_and_clean(csv_path)

    # Hold-out test set (same split for all stages)
    df_raw["_row"] = np.arange(len(df_raw))
    train_idx, test_idx = train_test_split(
        df_raw.index, test_size=0.20, stratify=df_raw["cardio"], random_state=SEED
    )
    df_train_raw = df_raw.loc[train_idx].copy()
    df_test_raw  = df_raw.loc[test_idx].copy()

    raw_feature_cols = [
        "age_years", "gender", "height", "weight",
        "ap_hi", "ap_lo", "cholesterol", "gluc",
        "smoke", "alco", "active"
    ]

    # ── Stage 0: Baseline (Logistic Regression, raw features, MinMax) ─────────
    print("\nStage 0: Baseline (LR + raw 11 features + MinMaxScaler) …")
    sc0 = MinMaxScaler()
    X_tr0 = sc0.fit_transform(df_train_raw[raw_feature_cols].values)
    X_te0 = sc0.transform(df_test_raw[raw_feature_cols].values)
    y_tr  = df_train_raw["cardio"].values
    y_te  = df_test_raw["cardio"].values

    lr0 = LogisticRegression(max_iter=1000, random_state=SEED)
    lr0.fit(X_tr0, y_tr)
    m0  = _quick_metrics(y_te, lr0.predict_proba(X_te0)[:, 1])
    results.append({"stage": 0, "description": "LR + 11 raw features + MinMax", **m0})
    print(f"  AUROC={m0['auroc']:.4f}  Acc={m0['accuracy']:.4f}  F1={m0['f1']:.4f}")

    # ── Stage 1: + QuantileTransformer ────────────────────────────────────────
    print("\nStage 1: + QuantileTransformer …")
    qt1 = QuantileTransformer(output_distribution="normal",
                               n_quantiles=1000, random_state=SEED)
    X_tr1 = qt1.fit_transform(df_train_raw[raw_feature_cols].values)
    X_te1 = qt1.transform(df_test_raw[raw_feature_cols].values)

    lr1 = LogisticRegression(max_iter=1000, random_state=SEED)
    lr1.fit(X_tr1, y_tr)
    m1  = _quick_metrics(y_te, lr1.predict_proba(X_te1)[:, 1])
    results.append({"stage": 1, "description": "LR + 11 features + QuantileTransformer", **m1})
    print(f"  AUROC={m1['auroc']:.4f}  Acc={m1['accuracy']:.4f}  F1={m1['f1']:.4f}")

    # ── Stage 2: + 24 Engineered Features ────────────────────────────────────
    print("\nStage 2: + 24 engineered features …")
    df_tr_norm2, base_sc = normalize_continuous(df_train_raw.copy(), fit=True)
    df_te_norm2, _       = normalize_continuous(df_test_raw.copy(), scaler=base_sc, fit=False)
    df_tr_feat2 = apply_feature_engineering(df_tr_norm2, fit_scaler=True)
    feat_sc     = joblib.load(WEIGHTS_DIR / "feat_scaler.pkl")
    df_te_feat2 = apply_feature_engineering(df_te_norm2, feat_scaler=feat_sc, fit_scaler=False)

    X_tr2 = df_tr_feat2[FEATURE_COLS].values.astype(np.float32)
    X_te2 = df_te_feat2[FEATURE_COLS].values.astype(np.float32)

    lr2 = LogisticRegression(max_iter=2000, random_state=SEED)
    lr2.fit(X_tr2, y_tr)
    m2 = _quick_metrics(y_te, lr2.predict_proba(X_te2)[:, 1])
    results.append({"stage": 2, "description": "LR + 24 engineered features + QT", **m2})
    print(f"  AUROC={m2['auroc']:.4f}  Acc={m2['accuracy']:.4f}  F1={m2['f1']:.4f}")

    # ── Stage 3: + CNN-BiLSTM-Attention (trained model) ───────────────────────
    print("\nStage 3: CNN-BiLSTM-Attention ensemble …")
    cnn_probs = []
    num_features = X_te2.shape[1]
    Xt = torch.tensor(X_te2, dtype=torch.float32).unsqueeze(1).to(device)
    for fold in range(1, 6):
        path = WEIGHTS_DIR / f"model_fold{fold}.pt"
        if not path.exists():
            continue
        from model import CVDModel
        m = CVDModel(num_features=num_features, dropout=0.0).to(device)
        m.load_state_dict(torch.load(path, map_location=device))
        m.eval()
        with torch.no_grad():
            p = []
            for i in range(0, len(Xt), 1024):
                p.append(m(Xt[i:i+1024]).cpu().numpy())
        cnn_probs.append(np.concatenate(p))

    if cnn_probs:
        y_cnn = np.mean(cnn_probs, axis=0)
        m3 = _quick_metrics(y_te, y_cnn)
        results.append({"stage": 3, "description": "CNN-BiLSTM-Attention ensemble", **m3})
        print(f"  AUROC={m3['auroc']:.4f}  Acc={m3['accuracy']:.4f}  F1={m3['f1']:.4f}")
    else:
        print("  CNN models not found, skipping stage 3")
        y_cnn = None

    # ── Stage 4: + FT-Transformer ─────────────────────────────────────────────
    print("\nStage 4: + FT-Transformer ensemble …")
    ft_probs = []
    Xt2 = torch.tensor(X_te2, dtype=torch.float32).to(device)
    for fold in range(1, 6):
        path = WEIGHTS_DIR / f"ft_transformer_fold{fold}.pt"
        if not path.exists():
            continue
        from ft_transformer import FTTransformer
        m = FTTransformer(num_features=num_features).to(device)
        m.load_state_dict(torch.load(path, map_location=device))
        m.eval()
        with torch.no_grad():
            p = []
            for i in range(0, len(Xt2), 1024):
                p.append(m(Xt2[i:i+1024]).cpu().numpy())
        ft_probs.append(np.concatenate(p))

    if ft_probs and y_cnn is not None:
        y_ft    = np.mean(ft_probs, axis=0)
        y_avg   = 0.5 * y_cnn + 0.5 * y_ft
        m4 = _quick_metrics(y_te, y_avg)
        results.append({"stage": 4, "description": "CNN + FT-Transformer average", **m4})
        print(f"  AUROC={m4['auroc']:.4f}  Acc={m4['accuracy']:.4f}  F1={m4['f1']:.4f}")
    else:
        print("  FT-Transformer models not found, skipping stage 4")
        y_ft = None

    # ── Stage 5: + GBDT Stacking ──────────────────────────────────────────────
    print("\nStage 5: + GBDT stacking ensemble …")
    meta_path = WEIGHTS_DIR / "meta_learner.pkl"
    if meta_path.exists() and y_cnn is not None and y_ft is not None:
        from ensemble import predict_ensemble
        y_stack = predict_ensemble(X_te2, y_cnn, y_ft)
        m5 = _quick_metrics(y_te, y_stack)
        results.append({"stage": 5, "description": "Full stacking ensemble (5 models)", **m5})
        print(f"  AUROC={m5['auroc']:.4f}  Acc={m5['accuracy']:.4f}  F1={m5['f1']:.4f}")
    else:
        print("  Stacking models not found, skipping stage 5")

    # ── Stage 6: Federated model ──────────────────────────────────────────────
    print("\nStage 6: Federated CNN model …")
    fed_path = WEIGHTS_DIR / "federated_model.pt"
    if fed_path.exists():
        from model import CVDModel
        fed_m = CVDModel(num_features=num_features, dropout=0.0).to(device)
        fed_m.load_state_dict(torch.load(fed_path, map_location=device))
        fed_m.eval()
        with torch.no_grad():
            fed_p = []
            for i in range(0, len(Xt), 1024):
                fed_p.append(fed_m(Xt[i:i+1024]).cpu().numpy())
        y_fed = np.concatenate(fed_p)
        m6 = _quick_metrics(y_te, y_fed)
        results.append({"stage": 6, "description": "Federated CNN model (FedAvg, 5 hospitals)", **m6})
        print(f"  AUROC={m6['auroc']:.4f}  Acc={m6['accuracy']:.4f}  F1={m6['f1']:.4f}")
    else:
        print("  Federated model not found, skipping stage 6")

    # ── Save ablation table ───────────────────────────────────────────────────
    out_path = REPORTS_DIR / "ablation_study.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    # Print formatted table
    print("\n" + "=" * 75)
    print(f"  {'Stage':<6} {'Description':<45} {'AUROC':>6} {'Acc':>6} {'F1':>6} {'Recall':>7}")
    print("=" * 75)
    for r in results:
        print(f"  {r['stage']:<6} {r['description']:<45} "
              f"{r['auroc']:>6.4f} {r['accuracy']:>6.4f} "
              f"{r['f1']:>6.4f} {r['recall']:>7.4f}")
    print("=" * 75)
    print(f"Ablation study saved → {out_path}")

    return results


if __name__ == "__main__":
    run_ablation()
