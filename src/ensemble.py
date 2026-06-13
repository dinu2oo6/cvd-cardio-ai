"""
ensemble.py — 5-model stacking ensemble for CVD prediction.

Models:
  1. CNN-BiLSTM-Attention  (DL, 5-fold)
  2. FT-Transformer        (DL, 5-fold)
  3. LightGBM              (GBDT, Optuna-tuned)
  4. XGBoost               (GBDT, Optuna-tuned)
  5. CatBoost              (GBDT, handles categoricals)

Meta-learner: Logistic Regression on OOF predictions → final stacked probability.
"""

import numpy as np
import pandas as pd
import json
import joblib
import optuna
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.calibration import CalibratedClassifierCV

import lightgbm as lgb
import xgboost as xgb
import catboost as cb

optuna.logging.set_verbosity(optuna.logging.WARNING)

BASE_DIR    = Path(__file__).resolve().parent.parent
WEIGHTS_DIR = BASE_DIR / "outputs" / "model_weights"
REPORTS_DIR = BASE_DIR / "outputs" / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)

SEED    = 42
N_FOLDS = 5


# ── LightGBM ──────────────────────────────────────────────────────────────────

def _lgb_objective(trial, X_tr, y_tr, X_val, y_val):
    params = {
        "objective":        "binary",
        "metric":           "auc",
        "verbosity":        -1,
        "boosting_type":    "gbdt",
        "n_estimators":     trial.suggest_int("n_estimators", 400, 1500),
        "learning_rate":    trial.suggest_float("lr", 0.01, 0.15, log=True),
        "num_leaves":       trial.suggest_int("num_leaves", 31, 127),
        "max_depth":        trial.suggest_int("max_depth", 4, 10),
        "min_child_samples":trial.suggest_int("min_child_samples", 10, 60),
        "subsample":        trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_alpha":        trial.suggest_float("reg_alpha", 1e-4, 1.0, log=True),
        "reg_lambda":       trial.suggest_float("reg_lambda", 1e-4, 1.0, log=True),
        "random_state":     SEED,
    }
    model = lgb.LGBMClassifier(**params)
    model.fit(X_tr, y_tr,
              eval_set=[(X_val, y_val)],
              callbacks=[lgb.early_stopping(50, verbose=False),
                         lgb.log_evaluation(-1)])
    return roc_auc_score(y_val, model.predict_proba(X_val)[:, 1])


def train_lgb(X: np.ndarray, y: np.ndarray, n_trials: int = 40):
    print("  Tuning LightGBM …")
    split = int(len(X) * 0.8)
    X_tr, X_val = X[:split], X[split:]
    y_tr, y_val = y[:split], y[split:]

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(lambda t: _lgb_objective(t, X_tr, y_tr, X_val, y_val),
                   n_trials=n_trials, show_progress_bar=False)
    best = study.best_params
    best.update({"objective": "binary", "metric": "auc",
                 "verbosity": -1, "random_state": SEED})

    model = lgb.LGBMClassifier(**best)
    model.fit(X, y)
    joblib.dump(model, WEIGHTS_DIR / "lgb_model.pkl")
    print(f"  LGB best AUROC={study.best_value:.4f}  params={best}")
    return model


# ── XGBoost ───────────────────────────────────────────────────────────────────

def _xgb_objective(trial, X_tr, y_tr, X_val, y_val):
    params = {
        "objective":        "binary:logistic",
        "eval_metric":      "auc",
        "n_estimators":     trial.suggest_int("n_estimators", 400, 1500),
        "learning_rate":    trial.suggest_float("lr", 0.01, 0.15, log=True),
        "max_depth":        trial.suggest_int("max_depth", 3, 9),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        "subsample":        trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "gamma":            trial.suggest_float("gamma", 0.0, 0.5),
        "reg_alpha":        trial.suggest_float("reg_alpha", 1e-4, 1.0, log=True),
        "reg_lambda":       trial.suggest_float("reg_lambda", 1e-4, 1.0, log=True),
        "random_state":     SEED,
        "tree_method":      "hist",
        "verbosity":        0,
    }
    model = xgb.XGBClassifier(**params, early_stopping_rounds=50,
                               callbacks=[])
    model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
    return roc_auc_score(y_val, model.predict_proba(X_val)[:, 1])


def train_xgb(X: np.ndarray, y: np.ndarray, n_trials: int = 40):
    print("  Tuning XGBoost …")
    split = int(len(X) * 0.8)
    X_tr, X_val = X[:split], X[split:]
    y_tr, y_val = y[:split], y[split:]

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(lambda t: _xgb_objective(t, X_tr, y_tr, X_val, y_val),
                   n_trials=n_trials, show_progress_bar=False)
    best = study.best_params
    best.update({"objective": "binary:logistic", "eval_metric": "auc",
                 "tree_method": "hist", "verbosity": 0, "random_state": SEED})

    model = xgb.XGBClassifier(**best)
    model.fit(X, y)
    joblib.dump(model, WEIGHTS_DIR / "xgb_model.pkl")
    print(f"  XGB best AUROC={study.best_value:.4f}")
    return model


# ── CatBoost ──────────────────────────────────────────────────────────────────

def train_catboost(X: np.ndarray, y: np.ndarray):
    print("  Training CatBoost …")
    model = cb.CatBoostClassifier(
        iterations=1000,
        learning_rate=0.05,
        depth=6,
        l2_leaf_reg=3,
        loss_function="Logloss",
        eval_metric="AUC",
        random_seed=SEED,
        verbose=0,
        early_stopping_rounds=50,
    )
    split = int(len(X) * 0.8)
    model.fit(X[:split], y[:split],
              eval_set=(X[split:], y[split:]),
              verbose=0)
    joblib.dump(model, WEIGHTS_DIR / "cat_model.pkl")
    return model


# ── OOF stacking ──────────────────────────────────────────────────────────────

def build_oof_predictions(
    X: np.ndarray,
    y: np.ndarray,
    dl_probs: np.ndarray,       # pre-computed DL 5-fold ensemble probs (N,)
    ft_probs: np.ndarray,       # pre-computed FT-Transformer probs (N,)
    n_trials_lgb: int = 40,
    n_trials_xgb: int = 40,
):
    """
    Build OOF predictions for LGB, XGB, CatBoost.
    Returns stacked feature matrix (N, 5) and trained meta-learner.
    """
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)

    oof_lgb = np.zeros(len(X))
    oof_xgb = np.zeros(len(X))
    oof_cat = np.zeros(len(X))

    print("\nBuilding OOF predictions for GBDT models …")
    for fold, (tr_idx, val_idx) in enumerate(skf.split(X, y), 1):
        print(f"  Fold {fold}/{N_FOLDS}")
        X_tr, X_val = X[tr_idx], X[val_idx]
        y_tr, y_val = y[tr_idx], y[val_idx]

        # LightGBM
        lgb_m = lgb.LGBMClassifier(
            n_estimators=800, learning_rate=0.05, num_leaves=63,
            subsample=0.8, colsample_bytree=0.8, random_state=SEED,
            verbosity=-1
        )
        lgb_m.fit(X_tr, y_tr,
                  eval_set=[(X_val, y_val)],
                  callbacks=[lgb.early_stopping(50, verbose=False),
                             lgb.log_evaluation(-1)])
        oof_lgb[val_idx] = lgb_m.predict_proba(X_val)[:, 1]

        # XGBoost
        xgb_m = xgb.XGBClassifier(
            n_estimators=800, learning_rate=0.05, max_depth=6,
            subsample=0.8, colsample_bytree=0.8, random_state=SEED,
            tree_method="hist", verbosity=0, early_stopping_rounds=50,
        )
        xgb_m.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
        oof_xgb[val_idx] = xgb_m.predict_proba(X_val)[:, 1]

        # CatBoost
        cat_m = cb.CatBoostClassifier(
            iterations=800, learning_rate=0.05, depth=6,
            random_seed=SEED, verbose=0, early_stopping_rounds=50,
        )
        cat_m.fit(X_tr, y_tr, eval_set=(X_val, y_val), verbose=0)
        oof_cat[val_idx] = cat_m.predict_proba(X_val)[:, 1]

    # Stack: [DL, FT-Transformer, LGB, XGB, CatBoost]
    stacked = np.column_stack([dl_probs, ft_probs, oof_lgb, oof_xgb, oof_cat])

    print("\nTraining meta-learner (Logistic Regression) …")
    meta = LogisticRegression(C=1.0, max_iter=1000, random_state=SEED)
    meta = CalibratedClassifierCV(meta, cv=5, method="isotonic")
    meta.fit(stacked, y)

    auroc = roc_auc_score(y, meta.predict_proba(stacked)[:, 1])
    acc   = accuracy_score(y, meta.predict(stacked))
    print(f"  Meta-learner AUROC={auroc:.4f}  Acc={acc:.4f}")

    joblib.dump(meta, WEIGHTS_DIR / "meta_learner.pkl")

    # Train and save final GBDT models on full data
    print("\nTraining final GBDT models on full dataset …")
    train_lgb(X, y, n_trials=n_trials_lgb)
    train_xgb(X, y, n_trials=n_trials_xgb)
    train_catboost(X, y)

    oof_stats = {
        "lgb_auroc":  float(roc_auc_score(y, oof_lgb)),
        "xgb_auroc":  float(roc_auc_score(y, oof_xgb)),
        "cat_auroc":  float(roc_auc_score(y, oof_cat)),
        "dl_auroc":   float(roc_auc_score(y, dl_probs)),
        "ft_auroc":   float(roc_auc_score(y, ft_probs)),
        "meta_auroc": float(auroc),
        "meta_acc":   float(acc),
    }
    with open(REPORTS_DIR / "ensemble_stats.json", "w") as f:
        json.dump(oof_stats, f, indent=2)
    print("\nEnsemble OOF stats:")
    for k, v in oof_stats.items():
        print(f"  {k}: {v:.4f}")

    return meta, stacked, oof_stats


def predict_ensemble(
    X: np.ndarray,
    dl_probs: np.ndarray,
    ft_probs: np.ndarray,
) -> np.ndarray:
    """Run final stacked ensemble inference on new data."""
    lgb_model = joblib.load(WEIGHTS_DIR / "lgb_model.pkl")
    xgb_model = joblib.load(WEIGHTS_DIR / "xgb_model.pkl")
    cat_model = joblib.load(WEIGHTS_DIR / "cat_model.pkl")
    meta      = joblib.load(WEIGHTS_DIR / "meta_learner.pkl")

    lgb_p = lgb_model.predict_proba(X)[:, 1]
    xgb_p = xgb_model.predict_proba(X)[:, 1]
    cat_p = cat_model.predict_proba(X)[:, 1]

    stacked = np.column_stack([dl_probs, ft_probs, lgb_p, xgb_p, cat_p])
    return meta.predict_proba(stacked)[:, 1]
