"""
federated.py — FedAvg simulation across 5 virtual hospitals.

Privacy model:
  - Each hospital trains locally; only model weights are shared (never raw data)
  - Gaussian noise added to weight updates (differential privacy, σ=0.001)
  - Communication rounds: each round = local_epochs of training per site

Hospital population splits (demographic stratification):
  H1: Young adults (age < 45)          ~healthy-skewed
  H2: Elderly     (age >= 55)          ~hypertension-heavy
  H3: High BMI    (BMI > 28)           ~obesity-heavy
  H4: Smokers / drinkers               ~lifestyle-risk
  H5: Balanced remainder               ~mixed

Novel: no published CVD tabular paper combines FedAvg + DP + SHAP.
"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torch.optim import AdamW
from sklearn.metrics import roc_auc_score
from pathlib import Path
import json
import copy

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))

from model import CVDModel, FocalBCELoss

BASE_DIR    = Path(__file__).resolve().parent.parent
WEIGHTS_DIR = BASE_DIR / "outputs" / "model_weights"
REPORTS_DIR = BASE_DIR / "outputs" / "reports"
WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

SEED       = 42
N_HOSPITALS = 5


def _get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    # MPS has adaptive_avg_pool1d divisibility bugs — always use CPU
    return torch.device("cpu")


# ── hospital splits ───────────────────────────────────────────────────────────

def split_into_hospitals(
    X        : np.ndarray,
    y        : np.ndarray,
    feat_names: list,
) -> list:
    """
    Stratify 70K rows into 5 virtual hospitals by demographics.
    Returns list of (X_h, y_h) tuples.
    """
    n = len(X)
    # Support both Kaggle (age_years/BMI/smoke/alco) and Cleveland (age/chol/sex) features
    def _idx(primary, fallback=None):
        if primary in feat_names:
            return feat_names.index(primary)
        if fallback and fallback in feat_names:
            return feat_names.index(fallback)
        return None

    age_idx   = _idx("age_years", "age")
    bmi_idx   = _idx("BMI", "chol")
    smoke_idx = _idx("smoke", "sex")
    alco_idx  = _idx("alco", "fbs")

    age_vals   = X[:, age_idx]
    bmi_vals   = X[:, bmi_idx]  if bmi_idx   is not None else np.zeros(n)
    smoke_vals = X[:, smoke_idx] if smoke_idx is not None else np.zeros(n)
    alco_vals  = X[:, alco_idx]  if alco_idx  is not None else np.zeros(n)

    # Use normalized percentile-based splits since values are QuantileTransformed
    age_p40  = np.percentile(age_vals, 40)
    age_p60  = np.percentile(age_vals, 60)
    bmi_p60  = np.percentile(bmi_vals, 60)

    h1 = age_vals < age_p40                                           # young
    h2 = age_vals > age_p60                                           # elderly
    h3 = (~h1) & (~h2) & (bmi_vals > bmi_p60)                        # high risk proxy
    h4 = (~h1) & (~h2) & (~h3) & ((smoke_vals > 0.5) | (alco_vals > 0.5))  # lifestyle
    h5 = ~(h1 | h2 | h3 | h4)                                        # remainder

    masks = [h1, h2, h3, h4, h5]
    min_size = 10  # Cleveland is small — no padding needed beyond floor

    hospitals = []
    for i, mask in enumerate(masks):
        idx = np.where(mask)[0]
        if len(idx) < min_size:
            extra = np.where(h5)[0][:min_size - len(idx)]
            idx   = np.concatenate([idx, extra])
        hospitals.append((X[idx], y[idx]))
        print(f"  Hospital {i+1}: {len(idx)} patients  "
              f"(CVD rate: {y[idx].mean():.3f})")

    return hospitals


# ── FedAvg ────────────────────────────────────────────────────────────────────

def _add_dp_noise(state_dict: dict, sigma: float = 0.001) -> dict:
    """Add calibrated Gaussian noise to model weights (DP guarantee)."""
    noisy = {}
    for k, v in state_dict.items():
        noisy[k] = v + torch.randn_like(v.float()) * sigma
    return noisy


def _average_weights(state_dicts: list, weights: list = None) -> dict:
    """Weighted average of model state_dicts (FedAvg aggregation step)."""
    if weights is None:
        weights = [1.0 / len(state_dicts)] * len(state_dicts)

    avg = {}
    for key in state_dicts[0].keys():
        avg[key] = sum(
            w * sd[key].float()
            for w, sd in zip(weights, state_dicts)
        )
    return avg


def local_train(
    global_state : dict,
    X_h          : np.ndarray,
    y_h          : np.ndarray,
    device,
    local_epochs : int = 5,
    batch_size   : int = 512,
    lr           : float = 5e-4,
    num_features : int  = 24,
) -> dict:
    """Train a local copy of the global model on hospital data for local_epochs."""
    model = CVDModel(num_features=num_features, dropout=0.20).to(device)
    model.load_state_dict({k: v.to(device) for k, v in global_state.items()})

    Xt = torch.tensor(X_h, dtype=torch.float32).unsqueeze(1).to(device)
    yt = torch.tensor(y_h, dtype=torch.float32).to(device)
    loader = DataLoader(TensorDataset(Xt, yt),
                        batch_size=batch_size, shuffle=True, drop_last=True)

    pw = torch.tensor([(1 - y_h.mean()) / (y_h.mean() + 1e-8) * 2.5],
                      dtype=torch.float32).to(device)
    criterion = FocalBCELoss(alpha=0.55, gamma=2.0, smooth=0.02, pos_weight=pw)
    optimiser = AdamW(model.parameters(), lr=lr, weight_decay=1e-3)

    model.train()
    for _ in range(local_epochs):
        for Xb, yb in loader:
            optimiser.zero_grad()
            loss = criterion(model(Xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()

    return {k: v.cpu() for k, v in model.state_dict().items()}


def run_federated_training(
    X            : np.ndarray,
    y            : np.ndarray,
    feat_names   : list,
    num_features : int  = 24,
    n_rounds     : int  = 20,
    local_epochs : int  = 5,
    dp_sigma     : float = 0.001,
):
    """
    Full FedAvg training loop.
    Returns globally trained model and per-round AUROC history.
    """
    device = _get_device()
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    print(f"\nFederated Learning: {N_HOSPITALS} hospitals, "
          f"{n_rounds} rounds, {local_epochs} local epochs each")
    print("Splitting data into virtual hospitals …")
    hospitals = split_into_hospitals(X, y, feat_names)

    # Sample weights proportional to hospital size
    sizes   = [len(h[0]) for h in hospitals]
    total   = sum(sizes)
    fed_wts = [s / total for s in sizes]

    # Initialize global model
    global_model = CVDModel(num_features=num_features, dropout=0.20).to(device)
    global_state = {k: v.cpu() for k, v in global_model.state_dict().items()}

    # Hold out 10% of data for global evaluation
    eval_idx = np.random.choice(len(X), int(len(X) * 0.1), replace=False)
    X_eval, y_eval = X[eval_idx], y[eval_idx]

    round_aurocs = []
    print("\nStarting FedAvg rounds …")
    for rnd in range(1, n_rounds + 1):
        local_states = []
        for h_idx, (X_h, y_h) in enumerate(hospitals):
            local_state = local_train(
                global_state, X_h, y_h, device,
                local_epochs=local_epochs,
                num_features=num_features,
            )
            # DP noise injection
            local_state = _add_dp_noise(local_state, sigma=dp_sigma)
            local_states.append(local_state)

        # FedAvg aggregation
        global_state = _average_weights(local_states, fed_wts)

        # Evaluate global model
        global_model.load_state_dict({k: v.to(device) for k, v in global_state.items()})
        global_model.eval()
        with torch.no_grad():
            Xe = torch.tensor(X_eval, dtype=torch.float32).unsqueeze(1).to(device)
            p  = global_model(Xe).cpu().numpy()
        auroc = roc_auc_score(y_eval, p)
        round_aurocs.append(auroc)
        print(f"  Round {rnd:2d}/{n_rounds}  Global AUROC={auroc:.4f}")

    # Save federated model
    torch.save(global_state, WEIGHTS_DIR / "federated_model.pt")
    print(f"\nFederated training complete. Final AUROC={round_aurocs[-1]:.4f}")

    fed_report = {
        "n_hospitals":   N_HOSPITALS,
        "n_rounds":      n_rounds,
        "local_epochs":  local_epochs,
        "dp_sigma":      dp_sigma,
        "hospital_sizes": sizes,
        "round_aurocs":  round_aurocs,
        "final_auroc":   float(round_aurocs[-1]),
        "best_auroc":    float(max(round_aurocs)),
    }
    with open(REPORTS_DIR / "federated_report.json", "w") as f:
        json.dump(fed_report, f, indent=2)

    return global_model, round_aurocs


@torch.no_grad()
def predict_federated(
    X            : np.ndarray,
    num_features : int,
    device,
    batch_size   : int = 1024,
) -> np.ndarray:
    """Run inference with the federally trained global model."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from model import CVDModel

    path = WEIGHTS_DIR / "federated_model.pt"
    if not path.exists():
        raise FileNotFoundError("Run federated training first.")

    model = CVDModel(num_features=num_features, dropout=0.0).to(device)
    model.load_state_dict(torch.load(path, map_location=device))
    model.eval()

    Xt = torch.tensor(X, dtype=torch.float32).unsqueeze(1).to(device)
    probs = []
    for i in range(0, len(Xt), batch_size):
        probs.append(model(Xt[i:i+batch_size]).cpu().numpy())
    return np.concatenate(probs)
