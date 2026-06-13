"""
ft_transformer.py — Feature Tokenizer Transformer for tabular CVD prediction.

Architecture (from "Revisiting Deep Learning Models for Tabular Data", NeurIPS 2021):
  Each feature → learned embedding → [CLS] + embeddings → Transformer encoder
  → CLS token output → classification head

Novel for CVD tabular prediction — not used in any published CVD paper.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from pathlib import Path

BASE_DIR    = Path(__file__).resolve().parent.parent
WEIGHTS_DIR = BASE_DIR / "outputs" / "model_weights"


class FeatureTokenizer(nn.Module):
    """
    Converts each scalar feature into a d-dimensional embedding.
    Separate linear projection per feature (no shared weights).
    """

    def __init__(self, num_features: int, d_token: int):
        super().__init__()
        # Weight: (num_features, d_token), Bias: (num_features, d_token)
        self.weight = nn.Parameter(torch.empty(num_features, d_token))
        self.bias   = nn.Parameter(torch.zeros(num_features, d_token))
        nn.init.kaiming_uniform_(self.weight, nonlinearity="relu")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, F)  →  (B, F, d_token)
        return x.unsqueeze(-1) * self.weight.unsqueeze(0) + self.bias.unsqueeze(0)


class FTTransformer(nn.Module):
    """
    Feature Tokenizer Transformer.

    Hyperparams used:
      d_token      = 64    (embedding dim per feature)
      n_heads      = 8
      n_layers     = 3
      ffn_factor   = 4/3  (smaller FFN for tabular)
      dropout      = 0.1
    """

    def __init__(
        self,
        num_features : int  = 24,
        d_token      : int  = 64,
        n_heads      : int  = 8,
        n_layers     : int  = 3,
        ffn_factor   : float = 1.333,
        dropout      : float = 0.1,
    ):
        super().__init__()
        self.num_features = num_features
        self.d_token      = d_token

        # Feature tokenizer
        self.tokenizer = FeatureTokenizer(num_features, d_token)

        # [CLS] token
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_token))
        nn.init.normal_(self.cls_token, std=0.02)

        # Transformer encoder
        ffn_dim = int(d_token * ffn_factor)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model         = d_token,
            nhead           = n_heads,
            dim_feedforward = ffn_dim,
            dropout         = dropout,
            activation      = "gelu",
            batch_first     = True,
            norm_first      = True,   # Pre-LN for stability
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=n_layers, enable_nested_tensor=False
        )

        # Classification head on CLS token
        self.head = nn.Sequential(
            nn.LayerNorm(d_token),
            nn.Linear(d_token, d_token // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_token // 2, 1),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor, mc_dropout: bool = False) -> torch.Tensor:
        """
        x: (B, F)  →  scalar probability (B,)
        mc_dropout: keep dropout active during inference for uncertainty estimation
        """
        if mc_dropout:
            self.train()   # activates dropout layers
        # else: eval mode keeps dropout off for deterministic prediction

        # Tokenize features → (B, F, d_token)
        tokens = self.tokenizer(x)

        # Prepend [CLS] token → (B, F+1, d_token)
        cls = self.cls_token.expand(x.size(0), -1, -1)
        tokens = torch.cat([cls, tokens], dim=1)

        # Transformer encoding
        out = self.transformer(tokens)

        # Classification on CLS token (position 0)
        cls_out = out[:, 0, :]
        return torch.sigmoid(self.head(cls_out)).squeeze(1)


# ── training utilities ────────────────────────────────────────────────────────

def train_ft_transformer(
    X_train    : np.ndarray,
    y_train    : np.ndarray,
    X_val      : np.ndarray,
    y_val      : np.ndarray,
    device,
    fold       : int = 1,
    epochs     : int = 80,
    patience   : int = 10,
    batch_size : int = 512,
    lr         : float = 3e-4,
    ckpt_prefix: str = "ft_transformer",
) -> FTTransformer:
    from torch.utils.data import DataLoader, TensorDataset
    from torch.optim import AdamW
    from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
    import torch.nn as nn

    num_features = X_train.shape[1]
    model = FTTransformer(num_features=num_features).to(device)

    Xtr = torch.tensor(X_train, dtype=torch.float32).to(device)
    ytr = torch.tensor(y_train, dtype=torch.float32).to(device)
    Xvl = torch.tensor(X_val,   dtype=torch.float32).to(device)
    yvl = torch.tensor(y_val,   dtype=torch.float32).to(device)

    tr_loader = DataLoader(TensorDataset(Xtr, ytr),
                           batch_size=batch_size, shuffle=True, drop_last=True)

    # Pos weight for imbalanced classes
    pos_rate = y_train.mean()
    pos_w    = torch.tensor([(1 - pos_rate) / pos_rate], dtype=torch.float32).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_w * 2.5)

    optimizer  = AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    scheduler  = CosineAnnealingWarmRestarts(optimizer, T_0=20, eta_min=1e-5)

    best_val_loss = float("inf")
    no_improve    = 0
    best_state    = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    for epoch in range(1, epochs + 1):
        model.train()
        for Xb, yb in tr_loader:
            optimizer.zero_grad()
            # Get raw logit (before sigmoid) for numerical stability with BCEWithLogitsLoss
            tokens = torch.cat([model.cls_token.expand(Xb.size(0), -1, -1),
                                 model.tokenizer(Xb)], dim=1)
            logit  = model.head(model.transformer(tokens)[:, 0, :]).squeeze(1)
            loss   = criterion(logit, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            tokens_v  = torch.cat([model.cls_token.expand(Xvl.size(0), -1, -1),
                                    model.tokenizer(Xvl)], dim=1)
            logit_val = model.head(model.transformer(tokens_v)[:, 0, :]).squeeze(1)
            val_loss  = criterion(logit_val, yvl).item()

        if val_loss < best_val_loss - 1e-5:
            best_val_loss = val_loss
            best_state    = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve    = 0
        else:
            no_improve += 1
        if no_improve >= patience:
            break

    model.load_state_dict(best_state)
    torch.save(best_state, WEIGHTS_DIR / f"{ckpt_prefix}_fold{fold}.pt")
    print(f"  FT-Transformer fold {fold}: best_val_loss={best_val_loss:.4f}")
    return model


@torch.no_grad()
def predict_ft_ensemble_cleveland(
    X           : np.ndarray,
    num_features: int,
    device      = None,
    n_folds     : int = 10,
    ckpt_prefix : str = "cleveland_ft",
) -> np.ndarray:
    """Average predictions from Cleveland FT-Transformer fold checkpoints."""
    if device is None:
        device = torch.device("cpu")
    all_probs = []
    Xt = torch.tensor(X, dtype=torch.float32).to(device)
    for fold in range(1, n_folds + 1):
        path = WEIGHTS_DIR / f"{ckpt_prefix}_fold{fold}.pt"
        if not path.exists():
            continue
        model = FTTransformer(num_features=num_features).to(device)
        model.load_state_dict(torch.load(path, map_location=device))
        model.eval()
        probs = []
        for i in range(0, len(Xt), 512):
            probs.append(model(Xt[i:i+512]).cpu().numpy())
        all_probs.append(np.concatenate(probs))
    if not all_probs:
        return np.zeros(len(X))
    return np.mean(all_probs, axis=0)


@torch.no_grad()
def predict_ft_ensemble(
    X          : np.ndarray,
    num_features: int,
    device     = None,
    n_folds    : int = 5,
) -> np.ndarray:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    """Average predictions from all FT-Transformer fold checkpoints."""
    all_probs = []
    Xt = torch.tensor(X, dtype=torch.float32).to(device)

    for fold in range(1, n_folds + 1):
        path = WEIGHTS_DIR / f"ft_transformer_fold{fold}.pt"
        if not path.exists():
            continue
        model = FTTransformer(num_features=num_features).to(device)
        model.load_state_dict(torch.load(path, map_location=device))
        model.eval()

        probs = []
        bs    = 1024
        for i in range(0, len(Xt), bs):
            probs.append(model(Xt[i:i+bs]).cpu().numpy())
        all_probs.append(np.concatenate(probs))

    return np.mean(all_probs, axis=0)
