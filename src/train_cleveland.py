"""
train_cleveland.py — CNN-BiLSTM-Attention + FT-Transformer training on Cleveland+Statlog.

Key differences from train.py (Kaggle pipeline):
  - 10-fold CV (small dataset ~567 samples needs more folds)
  - SMOTE augmentation inside each fold (training only, never validation/test)
  - dropout=0.40 (was 0.20) — prevent overfitting on small dataset
  - batch_size=64  (was 1024)
  - max_epochs=150, patience=20
  - weight_decay=0.005
  - 27 Cleveland clinical features (vs 24 Kaggle)
  - Forces CPU inference (MPS segfault workaround)
"""

import json
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import roc_auc_score
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
import joblib

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))

from preprocess_cleveland import (
    load_cleveland, load_statlog, combine_datasets,
    normalize_continuous, CONTINUOUS_COLS_CLEVELAND,
)
from feature_engineering_cleveland import (
    apply_feature_engineering_cleveland,
    FEATURE_COLS_CLEVELAND, TARGET_COL,
)
from model import CVDModel, FocalBCELoss
from ft_transformer import FTTransformer, train_ft_transformer

BASE_DIR    = Path(__file__).resolve().parent.parent
DATA_DIR    = BASE_DIR / "data"
WEIGHTS_DIR = BASE_DIR / "outputs" / "model_weights"
PLOTS_DIR   = BASE_DIR / "outputs" / "plots"
WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

SEED        = 42
BATCH_SIZE  = 64
MAX_EPOCHS  = 150
PATIENCE    = 20
N_FOLDS     = 10
DROPOUT     = 0.40

# Always CPU for inference (MPS segfaults on Apple Silicon)
DEVICE = torch.device("cpu")
print(f"Device: {DEVICE}")


def seed_everything(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def oversample_minority(X: np.ndarray, y: np.ndarray) -> tuple:
    """Random oversampling of minority class in training fold only."""
    rng      = np.random.RandomState(SEED)
    pos_idx  = np.where(y == 1)[0]
    neg_idx  = np.where(y == 0)[0]
    n_maj    = max(len(pos_idx), len(neg_idx))
    n_min    = min(len(pos_idx), len(neg_idx))
    min_idx  = pos_idx if len(pos_idx) < len(neg_idx) else neg_idx
    extra    = rng.choice(min_idx, size=n_maj - n_min, replace=True)
    all_idx  = np.concatenate([np.arange(len(y)), extra])
    rng.shuffle(all_idx)
    return X[all_idx].astype(np.float32), y[all_idx].astype(np.float32)


def mixup(x: torch.Tensor, y: torch.Tensor, alpha: float = 0.1):
    lam = np.random.beta(alpha, alpha)
    idx = torch.randperm(x.size(0), device=x.device)
    return lam * x + (1 - lam) * x[idx], lam * y + (1 - lam) * y[idx]


def make_tensors(X: np.ndarray, y: np.ndarray, device, unsqueeze: bool = True):
    Xt = torch.tensor(X, dtype=torch.float32)
    if unsqueeze:
        Xt = Xt.unsqueeze(1)
    return Xt.to(device), torch.tensor(y, dtype=torch.float32).to(device)


def _pos_weight(y: np.ndarray) -> torch.Tensor:
    n_neg = (y == 0).sum()
    n_pos = (y == 1).sum()
    return torch.tensor([n_neg / max(n_pos, 1)], dtype=torch.float32)


def train_one_epoch(model, loader, criterion, optimiser):
    model.train()
    total_loss = 0.0
    for Xb, yb in loader:
        optimiser.zero_grad()
        Xb, yb = mixup(Xb, yb)
        pred   = model(Xb)
        loss   = criterion(pred, yb)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimiser.step()
        total_loss += loss.item() * Xb.size(0)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def val_loss_pass(model, loader, criterion):
    model.eval()
    total = 0.0
    for Xb, yb in loader:
        total += criterion(model(Xb), yb).item() * Xb.size(0)
    return total / len(loader.dataset)


def save_training_curves(history: dict, fold: int, tag: str = "cnn"):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    epochs = range(1, len(history["train_loss"]) + 1)
    axes[0].plot(epochs, history["train_loss"], label="Train")
    axes[0].plot(epochs, history["val_loss"],   label="Val")
    axes[0].set_title(f"Fold {fold} [{tag}] — Loss")
    axes[0].legend()
    axes[1].plot(epochs, history["val_auroc"], color="green")
    axes[1].set_title(f"Fold {fold} [{tag}] — Val AUROC")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / f"cleveland_training_{tag}_fold{fold}.png", dpi=120)
    plt.close(fig)


def train_cnn_fold(fold, X_tr, y_tr, X_val, y_val, num_features):
    seed_everything(SEED + fold)

    # Random oversampling on training fold only (SMOTE segfaults on Apple Silicon)
    X_tr_aug, y_tr_aug = oversample_minority(X_tr, y_tr)

    pw = _pos_weight(y_tr_aug).to(DEVICE)
    Xtr, ytr = make_tensors(X_tr_aug, y_tr_aug, DEVICE)
    Xvl, yvl = make_tensors(X_val,    y_val,    DEVICE)

    tr_loader  = DataLoader(TensorDataset(Xtr, ytr),
                            batch_size=BATCH_SIZE, shuffle=True, drop_last=False)
    val_loader = DataLoader(TensorDataset(Xvl, yvl),
                            batch_size=BATCH_SIZE, shuffle=False)

    model     = CVDModel(num_features=num_features, dropout=DROPOUT).to(DEVICE)
    criterion = FocalBCELoss(alpha=0.55, gamma=2.0, smooth=0.05, pos_weight=pw)
    optimiser = AdamW(model.parameters(), lr=5e-4, weight_decay=0.005)
    scheduler = CosineAnnealingWarmRestarts(optimiser, T_0=25, T_mult=1, eta_min=1e-5)

    best_auroc = 0.0
    no_improve = 0
    best_state = None
    history    = {"train_loss": [], "val_loss": [], "val_auroc": []}

    pbar = tqdm(range(1, MAX_EPOCHS + 1), desc=f"CNN Fold {fold}", unit="ep")
    for epoch in pbar:
        tr_loss  = train_one_epoch(model, tr_loader, criterion, optimiser)
        val_loss = val_loss_pass(model, val_loader, criterion)
        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_probs = torch.cat([model(Xb) for Xb, _ in val_loader]).cpu().numpy()
        val_auroc = roc_auc_score(y_val, val_probs)

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(val_loss)
        history["val_auroc"].append(val_auroc)

        if val_auroc > best_auroc + 1e-4:
            best_auroc = val_auroc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        pbar.set_postfix(tr_l=f"{tr_loss:.4f}", auroc=f"{val_auroc:.4f}")

        if no_improve >= PATIENCE:
            print(f"  Early stop @ epoch {epoch}")
            break

    model.load_state_dict(best_state)
    ckpt_path = WEIGHTS_DIR / f"cleveland_cnn_fold{fold}.pt"
    torch.save(best_state, ckpt_path)
    save_training_curves(history, fold, "cnn")
    print(f"  CNN Fold {fold}: best_auroc={best_auroc:.4f}")
    return model, best_auroc


def run_training_cleveland():
    seed_everything(SEED)
    print("Loading & preprocessing Cleveland + Statlog …")

    cleveland_df = load_cleveland()
    statlog_df   = load_statlog()
    combined     = combine_datasets(cleveland_df, statlog_df)
    combined, base_scaler = normalize_continuous(combined, fit=True)

    df_feat = apply_feature_engineering_cleveland(combined, fit_scaler=True)

    X_all = df_feat[FEATURE_COLS_CLEVELAND].values.astype(np.float32)
    y_all = df_feat[TARGET_COL].values.astype(np.float32)

    # 20% held-out test set (not used during training or CV)
    X, X_test, y, y_test = train_test_split(
        X_all, y_all, test_size=0.20, stratify=y_all, random_state=SEED
    )
    num_features = X.shape[1]
    print(f"Train: {X.shape}  |  Test: {X_test.shape}  |  Pos rate: {y.mean():.3f}")

    np.save(WEIGHTS_DIR / "cleveland_X_test.npy", X_test)
    np.save(WEIGHTS_DIR / "cleveland_y_test.npy", y_test)
    np.save(WEIGHTS_DIR / "cleveland_train_features.npy", X)
    np.save(WEIGHTS_DIR / "cleveland_train_labels.npy",   y)

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    cnn_aurocs, ft_aurocs = [], []
    oof_dl_probs = np.zeros(len(X))
    oof_ft_probs = np.zeros(len(X))

    for fold, (tr_idx, val_idx) in enumerate(skf.split(X, y), start=1):
        print(f"\n{'='*55}\n  Fold {fold} / {N_FOLDS}\n{'='*55}")

        # CNN-BiLSTM
        cnn_model, cnn_auroc = train_cnn_fold(
            fold, X[tr_idx], y[tr_idx], X[val_idx], y[val_idx], num_features
        )
        cnn_aurocs.append(cnn_auroc)

        cnn_model.eval()
        with torch.no_grad():
            Xval_t = torch.tensor(X[val_idx], dtype=torch.float32).unsqueeze(1).to(DEVICE)
            probs  = []
            for i in range(0, len(Xval_t), 256):
                probs.append(cnn_model(Xval_t[i:i+256]).cpu().numpy())
        oof_dl_probs[val_idx] = np.concatenate(probs)

        # FT-Transformer
        ft_model = train_ft_transformer(
            X[tr_idx], y[tr_idx], X[val_idx], y[val_idx],
            device=DEVICE, fold=fold,
            epochs=100, patience=15, batch_size=64,
            ckpt_prefix="cleveland_ft",
        )
        ft_model.eval()
        with torch.no_grad():
            Xval_t = torch.tensor(X[val_idx], dtype=torch.float32).to(DEVICE)
            ft_p   = ft_model(Xval_t).cpu().numpy()
        oof_ft_probs[val_idx] = ft_p
        ft_auroc = roc_auc_score(y[val_idx], ft_p)
        ft_aurocs.append(ft_auroc)
        print(f"  FT-Transformer fold {fold}: val_auroc={ft_auroc:.4f}")

    print(f"\n{'='*55}")
    print(f"CNN-BiLSTM  CV AUROC: {np.mean(cnn_aurocs):.4f} ± {np.std(cnn_aurocs):.4f}")
    print(f"FT-Transformer CV AUROC: {np.mean(ft_aurocs):.4f} ± {np.std(ft_aurocs):.4f}")

    np.save(WEIGHTS_DIR / "cleveland_oof_dl_probs.npy", oof_dl_probs)
    np.save(WEIGHTS_DIR / "cleveland_oof_ft_probs.npy", oof_ft_probs)

    summary = {
        "cnn_fold_aurocs":  [float(x) for x in cnn_aurocs],
        "cnn_mean_auroc":   float(np.mean(cnn_aurocs)),
        "ft_fold_aurocs":   [float(x) for x in ft_aurocs],
        "ft_mean_auroc":    float(np.mean(ft_aurocs)),
        "n_folds":          N_FOLDS,
        "dataset":          "cleveland+statlog",
        "n_train":          len(X),
        "n_test":           len(X_test),
    }
    (BASE_DIR / "outputs" / "reports").mkdir(parents=True, exist_ok=True)
    with open(BASE_DIR / "outputs" / "reports" / "cleveland_cv_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\nTraining complete. All weights saved.")


if __name__ == "__main__":
    run_training_cleveland()
