"""
ensemble_cleveland.py — Stacking ensemble for Cleveland+Statlog dataset.

Same architecture as ensemble.py but:
  - Uses cleveland_oof_dl_probs / cleveland_oof_ft_probs
  - 10-fold OOF for GBDT models
  - 100 Optuna trials per model (more tuning for small dataset)
  - Saves checkpoints with "cleveland_" prefix
"""

import numpy as np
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
N_FOLDS = 10


def _lgb_objective(trial, X_tr, y_tr, X_val, y_val):
    params = {
        "objective":         "binary",
        "metric":            "auc",
        "verbosity":         -1,
        "n_estimators":      trial.suggest_int("n_estimators", 200, 2000),
        "learning_rate":     trial.suggest_float("lr", 0.005, 0.1, log=True),
        "num_leaves":        trial.suggest_int("num_leaves", 15, 63),
        "max_depth":         trial.suggest_int("max_depth", 3, 8),
        "min_child_samples": trial.suggest_int("min_child_samples", 5, 30),
        "subsample":         trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree":  trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_alpha":         trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
        "reg_lambda":        trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
        "random_state":      SEED,
    }
    model = lgb.LGBMClassifier(**params)
    model.fit(X_tr, y_tr,
              eval_set=[(X_val, y_val)],
              callbacks=[lgb.early_stopping(80, verbose=False),
                         lgb.log_evaluation(-1)])
    return roc_auc_score(y_val, model.predict_proba(X_val)[:, 1])


def train_lgb_cleveland(X: np.ndarray, y: np.ndarray, n_trials: int = 100):
    print("  Tuning LightGBM (Cleveland) …")
    split = int(len(X) * 0.8)
    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(
        lambda t: _lgb_objective(t, X[:split], y[:split], X[split:], y[split:]),
        n_trials=n_trials, show_progress_bar=False,
    )
    best = study.best_params
    best.update({"objective": "binary", "metric": "auc", "verbosity": -1, "random_state": SEED})
    model = lgb.LGBMClassifier(**best)
    model.fit(X, y)
    joblib.dump(model, WEIGHTS_DIR / "cleveland_lgb_model.pkl")
    print(f"  LGB best AUROC={study.best_value:.4f}")
    return model


def _xgb_objective(trial, X_tr, y_tr, X_val, y_val):
    params = {
        "objective":        "binary:logistic",
        "eval_metric":      "auc",
        "n_estimators":     trial.suggest_int("n_estimators", 200, 2000),
        "learning_rate":    trial.suggest_float("lr", 0.005, 0.1, log=True),
        "max_depth":        trial.suggest_int("max_depth", 2, 7),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        "subsample":        trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "gamma":            trial.suggest_float("gamma", 0.0, 1.0),
        "reg_alpha":        trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
        "reg_lambda":       trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
        "random_state":     SEED,
        "tree_method":      "hist",
        "verbosity":        0,
    }
    model = xgb.XGBClassifier(**params, early_stopping_rounds=80)
    model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
    return roc_auc_score(y_val, model.predict_proba(X_val)[:, 1])


def train_xgb_cleveland(X: np.ndarray, y: np.ndarray, n_trials: int = 100):
    print("  Tuning XGBoost (Cleveland) …")
    split = int(len(X) * 0.8)
    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(
        lambda t: _xgb_objective(t, X[:split], y[:split], X[split:], y[split:]),
        n_trials=n_trials, show_progress_bar=False,
    )
    best = study.best_params
    best.update({"objective": "binary:logistic", "eval_metric": "auc",
                 "tree_method": "hist", "verbosity": 0, "random_state": SEED})
    model = xgb.XGBClassifier(**best)
    model.fit(X, y)
    joblib.dump(model, WEIGHTS_DIR / "cleveland_xgb_model.pkl")
    print(f"  XGB best AUROC={study.best_value:.4f}")
    return model


def train_catboost_cleveland(X: np.ndarray, y: np.ndarray):
    print("  Training CatBoost (Cleveland) …")
    split = int(len(X) * 0.8)
    model = cb.CatBoostClassifier(
        iterations=2000, learning_rate=0.02, depth=5,
        l2_leaf_reg=5, loss_function="Logloss", eval_metric="AUC",
        random_seed=SEED, verbose=0, early_stopping_rounds=100,
    )
    model.fit(X[:split], y[:split], eval_set=(X[split:], y[split:]), verbose=0)
    joblib.dump(model, WEIGHTS_DIR / "cleveland_cat_model.pkl")
    return model


def build_oof_predictions_cleveland(
    X        : np.ndarray,
    y        : np.ndarray,
    dl_probs : np.ndarray,
    ft_probs : np.ndarray,
    n_trials : int = 100,
):
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)

    oof_lgb = np.zeros(len(X))
    oof_xgb = np.zeros(len(X))
    oof_cat = np.zeros(len(X))

    print("\nBuilding OOF GBDT predictions …")
    for fold, (tr_idx, val_idx) in enumerate(skf.split(X, y), 1):
        print(f"  Fold {fold}/{N_FOLDS}")
        X_tr, X_val = X[tr_idx], X[val_idx]
        y_tr, y_val = y[tr_idx], y[val_idx]

        lgb_m = lgb.LGBMClassifier(
            n_estimators=800, learning_rate=0.03, num_leaves=31,
            subsample=0.8, colsample_bytree=0.8, random_state=SEED, verbosity=-1,
        )
        lgb_m.fit(X_tr, y_tr,
                  eval_set=[(X_val, y_val)],
                  callbacks=[lgb.early_stopping(80, verbose=False), lgb.log_evaluation(-1)])
        oof_lgb[val_idx] = lgb_m.predict_proba(X_val)[:, 1]

        xgb_m = xgb.XGBClassifier(
            n_estimators=800, learning_rate=0.03, max_depth=4,
            subsample=0.8, colsample_bytree=0.8, random_state=SEED,
            tree_method="hist", verbosity=0, early_stopping_rounds=80,
        )
        xgb_m.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
        oof_xgb[val_idx] = xgb_m.predict_proba(X_val)[:, 1]

        cat_m = cb.CatBoostClassifier(
            iterations=800, learning_rate=0.03, depth=5,
            random_seed=SEED, verbose=0, early_stopping_rounds=80,
        )
        cat_m.fit(X_tr, y_tr, eval_set=(X_val, y_val), verbose=0)
        oof_cat[val_idx] = cat_m.predict_proba(X_val)[:, 1]

    # Meta-learner input: [CNN, FT, LGB, XGB, CatBoost]
    stacked = np.column_stack([dl_probs, ft_probs, oof_lgb, oof_xgb, oof_cat])

    print("\nTraining meta-learner …")
    meta = LogisticRegression(C=1.0, max_iter=1000, random_state=SEED)
    meta = CalibratedClassifierCV(meta, cv=5, method="isotonic")
    meta.fit(stacked, y)

    auroc = roc_auc_score(y, meta.predict_proba(stacked)[:, 1])
    acc   = accuracy_score(y, meta.predict(stacked))
    print(f"  Meta-learner AUROC={auroc:.4f}  Acc={acc:.4f}")
    joblib.dump(meta, WEIGHTS_DIR / "cleveland_meta_learner.pkl")

    print("\nTraining final GBDT models …")
    train_lgb_cleveland(X, y, n_trials=n_trials)
    train_xgb_cleveland(X, y, n_trials=n_trials)
    train_catboost_cleveland(X, y)

    oof_stats = {
        "lgb_auroc":  float(roc_auc_score(y, oof_lgb)),
        "xgb_auroc":  float(roc_auc_score(y, oof_xgb)),
        "cat_auroc":  float(roc_auc_score(y, oof_cat)),
        "dl_auroc":   float(roc_auc_score(y, dl_probs)),
        "ft_auroc":   float(roc_auc_score(y, ft_probs)),
        "meta_auroc": float(auroc),
        "meta_acc":   float(acc),
    }
    with open(REPORTS_DIR / "cleveland_ensemble_stats.json", "w") as f:
        json.dump(oof_stats, f, indent=2)

    print("\nEnsemble OOF stats (Cleveland):")
    for k, v in oof_stats.items():
        print(f"  {k}: {v:.4f}")

    return meta, stacked, oof_stats


def predict_ensemble_cleveland(
    X        : np.ndarray,
    dl_probs : np.ndarray,
    ft_probs : np.ndarray,
) -> np.ndarray:
    lgb_model = joblib.load(WEIGHTS_DIR / "cleveland_lgb_model.pkl")
    xgb_model = joblib.load(WEIGHTS_DIR / "cleveland_xgb_model.pkl")
    cat_model = joblib.load(WEIGHTS_DIR / "cleveland_cat_model.pkl")
    meta      = joblib.load(WEIGHTS_DIR / "cleveland_meta_learner.pkl")

    lgb_p = lgb_model.predict_proba(X)[:, 1]
    xgb_p = xgb_model.predict_proba(X)[:, 1]
    cat_p = cat_model.predict_proba(X)[:, 1]

    stacked = np.column_stack([dl_probs, ft_probs, lgb_p, xgb_p, cat_p])
    return meta.predict_proba(stacked)[:, 1]
