"""
Helper script: runs only DL models (CNN + FT-Transformer) on external data.
Called as subprocess from external_validate_cleveland.py to avoid
CatBoost/XGBoost + PyTorch memory conflict on macOS.

Usage:
  python src/_ext_dl_predict.py <npy_input_path> <cnn_out_path> <ft_out_path>
"""

import sys
import numpy as np
import torch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import CVDModel
from ft_transformer import FTTransformer

BASE_DIR    = Path(__file__).resolve().parent.parent
WEIGHTS_DIR = BASE_DIR / "outputs" / "model_weights"


def _get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@torch.no_grad()
def predict_cnn(X: np.ndarray, device) -> np.ndarray:
    num_features = X.shape[1]
    Xt = torch.tensor(X, dtype=torch.float32).unsqueeze(1).to(device)
    fold_probs = []
    for fold in range(1, 11):
        path = WEIGHTS_DIR / f"cleveland_cnn_fold{fold}.pt"
        if not path.exists():
            continue
        m = CVDModel(num_features=num_features, dropout=0.0).to(device)
        m.load_state_dict(torch.load(path, map_location=device))
        m.eval()
        p = []
        for i in range(0, len(Xt), 256):
            p.append(m(Xt[i:i+256]).cpu().numpy())
        fold_probs.append(np.concatenate(p))
    return np.mean(fold_probs, axis=0)


@torch.no_grad()
def predict_ft(X: np.ndarray, device) -> np.ndarray:
    num_features = X.shape[1]
    Xt = torch.tensor(X, dtype=torch.float32).to(device)
    fold_probs = []
    for fold in range(1, 11):
        path = WEIGHTS_DIR / f"cleveland_ft_fold{fold}.pt"
        if not path.exists():
            continue
        m = FTTransformer(num_features=num_features).to(device)
        m.load_state_dict(torch.load(path, map_location=device))
        m.eval()
        p = []
        for i in range(0, len(Xt), 256):
            p.append(m(Xt[i:i+256]).cpu().numpy())
        fold_probs.append(np.concatenate(p))
    return np.mean(fold_probs, axis=0)


if __name__ == "__main__":
    npy_in, cnn_out, ft_out = sys.argv[1], sys.argv[2], sys.argv[3]
    X = np.load(npy_in)
    device = _get_device()
    np.save(cnn_out, predict_cnn(X, device))
    np.save(ft_out,  predict_ft(X, device))
    print(f"DL predictions saved: {cnn_out}, {ft_out}")
