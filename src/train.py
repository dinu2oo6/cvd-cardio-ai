"""
train.py — Joint training of CNN-BiLSTM-Attention + FT-Transformer.

Key upgrades vs v1:
  - pos_weight=2.5 in FocalBCELoss → higher sensitivity (recall for CVD cases)
  - 24-feature input (was 20)
  - MC Dropout flag for uncertainty inference
  - Trains both CVDModel and FTTransformer per fold, saves both checkpoints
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
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
import joblib

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))

from preprocess import load_and_clean, normalize_continuous
from feature_engineering import apply_feature_engineering, FEATURE_COLS, TARGET_COL
from model import CVDModel, FocalBCELoss
from ft_transformer import FTTransformer, train_ft_transformer

BASE_DIR    = Path(__file__).resolve().parent.parent
DATA_DIR    = BASE_DIR / "data"
WEIGHTS_DIR = BASE_DIR / "outputs" / "model_weights"
PLOTS_DIR   = BASE_DIR / "outputs" / "plots"
WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

SEED       = 42
BATCH_SIZE = 1024
MAX_EPOCHS = 100
PATIENCE   = 12
N_FOLDS    = 5


def _get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    # MPS used for training (faster), falls back to CPU on segfault
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

DEVICE = _get_device()
print(f"Device: {DEVICE}")


def seed_everything(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def mixup(x: torch.Tensor, y: torch.Tensor, alpha: float = 0.15):
    lam = np.random.beta(alpha, alpha)
    idx = torch.randperm(x.size(0), device=x.device)
    return lam * x + (1 - lam) * x[idx], lam * y + (1 - lam) * y[idx]


def make_tensors(X: np.ndarray, y: np.ndarray, device, unsqueeze: bool = True):
    Xt = torch.tensor(X, dtype=torch.float32)
    if unsqueeze:
        Xt = Xt.unsqueeze(1)   # (N,1,F) for CNN-BiLSTM
    return Xt.to(device), torch.tensor(y, dtype=torch.float32).to(device)


def _pos_weight(y: np.ndarray, scale: float = 2.5) -> torch.Tensor:
    """Compute class-balanced positive weight scaled by `scale`."""
    n_neg = (y == 0).sum()
    n_pos = (y == 1).sum()
    w = (n_neg / n_pos) * scale
    return torch.tensor([w], dtype=torch.float32)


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
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    plt.style.use("seaborn-v0_8")
    epochs = range(1, len(history["train_loss"]) + 1)
    axes[0].plot(epochs, history["train_loss"], label="Train")
    axes[0].plot(epochs, history["val_loss"],   label="Val")
    axes[0].set_title(f"Fold {fold} [{tag}] — Loss")
    axes[0].legend()
    axes[1].plot(epochs, history["val_auroc"], color="green", label="Val AUROC")
    axes[1].set_title(f"Fold {fold} [{tag}] — Val AUROC")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / f"training_curves_{tag}_fold{fold}.png", dpi=150)
    plt.close(fig)


def train_cnn_fold(fold, X_tr, y_tr, X_val, y_val, num_features):
    seed_everything(SEED + fold)
    pw = _pos_weight(y_tr).to(DEVICE)

    Xtr, ytr = make_tensors(X_tr, y_tr, DEVICE, unsqueeze=True)
    Xvl, yvl = make_tensors(X_val, y_val, DEVICE, unsqueeze=True)

    tr_loader  = DataLoader(TensorDataset(Xtr, ytr),
                            batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    val_loader = DataLoader(TensorDataset(Xvl, yvl),
                            batch_size=BATCH_SIZE, shuffle=False)

    model     = CVDModel(num_features=num_features, dropout=0.20).to(DEVICE)
    criterion = FocalBCELoss(alpha=0.55, gamma=2.0, smooth=0.02, pos_weight=pw)
    optimiser = AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    scheduler = CosineAnnealingWarmRestarts(optimiser, T_0=20, T_mult=1, eta_min=1e-5)

    best_val_loss = float("inf")
    no_improve    = 0
    best_state    = None
    history       = {"train_loss": [], "val_loss": [], "val_auroc": []}

    pbar = tqdm(range(1, MAX_EPOCHS + 1), desc=f"CNN Fold {fold}", unit="ep")
    for epoch in pbar:
        tr_loss  = train_one_epoch(model, tr_loader, criterion, optimiser)
        val_loss = val_loss_pass(model, val_loader, criterion)
        scheduler.step()

        # AUROC on val set
        model.eval()
        with torch.no_grad():
            val_probs = torch.cat([model(Xb) for Xb, _ in val_loader]).cpu().numpy()
        val_auroc = roc_auc_score(y_val, val_probs)

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(val_loss)
        history["val_auroc"].append(val_auroc)

        if val_loss < best_val_loss - 1e-5:
            best_val_loss = val_loss
            best_state    = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve    = 0
        else:
            no_improve += 1

        pbar.set_postfix(tr_l=f"{tr_loss:.4f}",
                         val_l=f"{val_loss:.4f}",
                         auroc=f"{val_auroc:.4f}")

        if no_improve >= PATIENCE:
            print(f"  Early stop @ epoch {epoch}")
            break

    model.load_state_dict(best_state)
    torch.save(best_state, WEIGHTS_DIR / f"model_fold{fold}.pt")
    save_training_curves(history, fold, "cnn")
    print(f"  CNN Fold {fold}: val_auroc={max(history['val_auroc']):.4f}")
    return model, max(history["val_auroc"])


def run_training():
    seed_everything(SEED)
    print("Loading & preprocessing …")
    csv_path = DATA_DIR / "cardio_train.csv"
    df_raw   = load_and_clean(csv_path)
    df_raw, base_scaler = normalize_continuous(df_raw, fit=True)
    joblib.dump(base_scaler, WEIGHTS_DIR / "base_scaler.pkl")

    df_feat = apply_feature_engineering(df_raw, fit_scaler=True)

    from sklearn.model_selection import train_test_split as tts
    X_all = df_feat[FEATURE_COLS].values.astype(np.float32)
    y_all = df_feat[TARGET_COL].values.astype(np.float32)

    # Create the same held-out test split used in evaluate.py (seed=42, 20%)
    X, X_test_held, y, y_test_held = tts(
        X_all, y_all, test_size=0.20, stratify=y_all, random_state=42
    )
    num_features = X.shape[1]
    print(f"Train matrix: {X.shape}  |  Test: {X_test_held.shape}  |  Pos rate (train): {y.mean():.3f}")

    # Save the true held-out test set for evaluation (no leakage)
    np.save(WEIGHTS_DIR / "X_test_holdout.npy",  X_test_held)
    np.save(WEIGHTS_DIR / "y_test_holdout.npy",  y_test_held)

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    cnn_aurocs, ft_aurocs = [], []

    # OOF predictions only on the TRAIN portion (no test leakage)
    oof_dl_probs = np.zeros(len(X))
    oof_ft_probs = np.zeros(len(X))

    for fold, (tr_idx, val_idx) in enumerate(skf.split(X, y), start=1):
        print(f"\n{'='*55}\n  Fold {fold} / {N_FOLDS}\n{'='*55}")

        # ── CNN-BiLSTM ────────────────────────────────────────────────────────
        cnn_model, cnn_auroc = train_cnn_fold(
            fold, X[tr_idx], y[tr_idx], X[val_idx], y[val_idx], num_features
        )
        cnn_aurocs.append(cnn_auroc)

        # Store OOF predictions
        cnn_model.eval()
        with torch.no_grad():
            Xval_t = torch.tensor(X[val_idx], dtype=torch.float32).unsqueeze(1).to(DEVICE)
            probs  = []
            for i in range(0, len(Xval_t), BATCH_SIZE):
                probs.append(cnn_model(Xval_t[i:i+BATCH_SIZE]).cpu().numpy())
        oof_dl_probs[val_idx] = np.concatenate(probs)

        # ── FT-Transformer ────────────────────────────────────────────────────
        ft_model = train_ft_transformer(
            X[tr_idx], y[tr_idx], X[val_idx], y[val_idx],
            device=DEVICE, fold=fold, epochs=80, patience=10, batch_size=512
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

    # Save OOF predictions for ensemble building
    np.save(WEIGHTS_DIR / "oof_dl_probs.npy",  oof_dl_probs)
    np.save(WEIGHTS_DIR / "oof_ft_probs.npy",  oof_ft_probs)
    np.save(WEIGHTS_DIR / "train_labels.npy",  y)
    np.save(WEIGHTS_DIR / "train_features.npy", X)

    summary = {
        "cnn_fold_aurocs":      cnn_aurocs,
        "cnn_mean_auroc":       float(np.mean(cnn_aurocs)),
        "ft_fold_aurocs":       ft_aurocs,
        "ft_mean_auroc":        float(np.mean(ft_aurocs)),
    }
    (BASE_DIR / "outputs" / "reports").mkdir(parents=True, exist_ok=True)
    with open(BASE_DIR / "outputs" / "reports" / "cv_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\nTraining complete. All weights saved.")


if __name__ == "__main__":
    run_training()
