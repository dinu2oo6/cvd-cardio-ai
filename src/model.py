"""
model.py — Enhanced CNN-BiLSTM-Attention architecture for CVD prediction.

Architecture overview:
  Input (batch, 1, num_features)
  → Multi-scale CNN (3 kernel sizes) with Residual blocks
  → BatchNorm + ReLU + Dropout
  → AdaptiveAvgPool → fixed sequence
  → 3-layer Bidirectional LSTM
  → 8-head Multi-Head Attention (with residual + LayerNorm)
  → Global Avg + Max pooling combined
  → Deep FC (with skip connection)
  → Sigmoid output

Loss  : Focal BCE
Optim : AdamW + CosineAnnealingWarmRestarts
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ── building blocks ───────────────────────────────────────────────────────────

class ResidualConvBlock(nn.Module):
    """1-D residual block: Conv → BN → ReLU → Conv → BN  (+skip)."""

    def __init__(self, channels: int, kernel_size: int = 3, dropout: float = 0.3):
        super().__init__()
        pad = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size, padding=pad, bias=False),
            nn.BatchNorm1d(channels),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel_size, padding=pad, bias=False),
            nn.BatchNorm1d(channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.block(x) + x, inplace=True)


class MultiScaleCNN(nn.Module):
    """Three parallel CNN branches (kernel 1, 3, 5) concatenated."""

    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.3):
        super().__init__()
        b = out_ch // 3
        rem = out_ch - 2 * b  # handle non-divisible out_ch
        self.b1 = self._branch(in_ch, b,   1)
        self.b3 = self._branch(in_ch, b,   3)
        self.b5 = self._branch(in_ch, rem, 5)
        self.drop = nn.Dropout(dropout)

    @staticmethod
    def _branch(in_ch, out_ch, k):
        return nn.Sequential(
            nn.Conv1d(in_ch, out_ch, k, padding=k // 2, bias=False),
            nn.BatchNorm1d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(torch.cat([self.b1(x), self.b3(x), self.b5(x)], dim=1))


class SelfAttentionPooling(nn.Module):
    """
    Weighted pooling: learn a scalar weight per time-step, softmax, then
    produce a weighted sum.  Keeps all LSTM information without discarding
    any dimension.
    """

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.attn = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, H)
        w = torch.softmax(self.attn(x), dim=1)   # (B, T, 1)
        return (x * w).sum(dim=1)                 # (B, H)


class CVDModel(nn.Module):
    def __init__(self, num_features: int = 24, dropout: float = 0.20):
        super().__init__()

        # ── stage 1: Multi-scale CNN ─────────────────────────────────────────
        self.ms_cnn = MultiScaleCNN(1, 96, dropout)
        self.res1   = ResidualConvBlock(96, 3, dropout)

        # ── stage 2: Deeper CNN ──────────────────────────────────────────────
        self.conv2  = nn.Sequential(
            nn.Conv1d(96, 192, 3, padding=1, bias=False),
            nn.BatchNorm1d(192),
            nn.ReLU(inplace=True),
        )
        self.res2   = ResidualConvBlock(192, 3, dropout)

        self.conv3  = nn.Sequential(
            nn.Conv1d(192, 256, 3, padding=1, bias=False),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
        )
        self.res3   = ResidualConvBlock(256, 3, dropout)

        # Adaptive pool: 20 → 4  (20 % 4 == 0, safe for MPS)
        self.pool   = nn.AdaptiveAvgPool1d(4)
        self.drop   = nn.Dropout(dropout)

        # ── stage 3: 3-layer BiLSTM ──────────────────────────────────────────
        lstm_hidden = 128
        self.lstm = nn.LSTM(
            input_size   = 256,
            hidden_size  = lstm_hidden,
            num_layers   = 3,
            bidirectional= True,
            dropout      = dropout,
            batch_first  = True,
        )
        lstm_out_dim = lstm_hidden * 2  # bidirectional → 256

        # ── stage 4: Multi-Head Attention ────────────────────────────────────
        self.mha  = nn.MultiheadAttention(
            embed_dim   = lstm_out_dim,
            num_heads   = 8,
            dropout     = 0.1,
            batch_first = True,
        )
        self.ln1  = nn.LayerNorm(lstm_out_dim)

        # ── stage 5: Dual pooling → context vector ───────────────────────────
        self.sa_pool = SelfAttentionPooling(lstm_out_dim)

        # ── stage 6: Deep FC with skip connection ────────────────────────────
        fc_in = lstm_out_dim * 2  # avg + sa_pool
        self.fc1  = nn.Linear(fc_in, 256)
        self.bn_1 = nn.BatchNorm1d(256)

        self.fc2  = nn.Linear(256, 128)
        self.bn_2 = nn.BatchNorm1d(128)
        self.skip = nn.Linear(fc_in, 128)   # skip: input → after fc2

        self.fc3  = nn.Linear(128, 64)
        self.bn_3 = nn.BatchNorm1d(64)

        self.out  = nn.Linear(64, 1)
        self.drop_fc = nn.Dropout(0.25)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 1, num_features)

        # CNN stages
        x = self.ms_cnn(x)
        x = self.res1(x)
        x = self.conv2(x)
        x = self.res2(x)
        x = self.conv3(x)
        x = self.res3(x)
        x = self.pool(x)        # (B, 256, 8)
        x = self.drop(x)

        # BiLSTM
        x = x.permute(0, 2, 1)             # (B, 8, 256)
        lstm_out, _ = self.lstm(x)          # (B, 8, 256)

        # MHA with residual + LayerNorm
        attn_out, _ = self.mha(lstm_out, lstm_out, lstm_out)
        x = self.ln1(lstm_out + attn_out)   # (B, 8, 256)

        # Dual pooling
        avg_vec = x.mean(dim=1)             # (B, 256)
        sa_vec  = self.sa_pool(x)           # (B, 256)
        x_in    = torch.cat([avg_vec, sa_vec], dim=1)  # (B, 512)

        # Deep FC
        h = self.drop_fc(F.gelu(self.bn_1(self.fc1(x_in))))   # (B, 256)
        h = self.drop_fc(F.gelu(self.bn_2(self.fc2(h))))       # (B, 128)
        h = h + self.skip(x_in)                                # skip connection
        h = self.drop_fc(F.gelu(self.bn_3(self.fc3(h))))       # (B, 64)

        return torch.sigmoid(self.out(h)).squeeze(1)            # (B,)


# ── loss function ─────────────────────────────────────────────────────────────

class FocalBCELoss(nn.Module):
    """
    Focal loss with optional positive-class weight for class imbalance.
    alpha      : base positive-class weight
    gamma      : focusing exponent (higher = more focus on hard examples)
    smooth     : label smoothing ε
    pos_weight : tensor scalar multiplied onto positive samples (cost-sensitive)
    """

    def __init__(
        self,
        alpha      : float = 0.55,
        gamma      : float = 2.0,
        smooth     : float = 0.02,
        pos_weight : torch.Tensor = None,
    ):
        super().__init__()
        self.alpha      = alpha
        self.gamma      = gamma
        self.smooth     = smooth
        self.pos_weight = pos_weight

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        target_s = target * (1 - self.smooth) + 0.5 * self.smooth

        bce = F.binary_cross_entropy(pred, target_s, reduction="none")

        pt = torch.where(target >= 0.5, pred, 1.0 - pred)
        focal_w = (1.0 - pt) ** self.gamma

        alpha_t = torch.where(target >= 0.5,
                               torch.tensor(self.alpha,       device=pred.device),
                               torch.tensor(1.0 - self.alpha, device=pred.device))

        if self.pos_weight is not None:
            pw = self.pos_weight.to(pred.device)
            alpha_t = torch.where(target >= 0.5, alpha_t * pw.squeeze(), alpha_t)

        loss = alpha_t * focal_w * bce
        return loss.mean()
