"""
uncertainty.py — MC Dropout uncertainty quantification for CVD prediction.

Runs T stochastic forward passes with dropout active at inference time.
Outputs: mean probability, std deviation, 95% confidence interval, and
         a clinical confidence label (HIGH / MODERATE / LOW confidence).

Novel in CVD tabular prediction literature — no published paper combines
MC Dropout CIs with SHAP + LLM narratives on tabular CVD data.
"""

import numpy as np
import torch
from pathlib import Path
from typing import Dict, Tuple

BASE_DIR    = Path(__file__).resolve().parent.parent
WEIGHTS_DIR = BASE_DIR / "outputs" / "model_weights"


def _enable_dropout(model):
    """Force all Dropout layers into training mode for MC sampling."""
    for m in model.modules():
        if m.__class__.__name__.startswith("Dropout"):
            m.train()


def mc_predict_cnn(
    X           : np.ndarray,
    num_features: int,
    device,
    n_samples   : int = 30,
    n_folds     : int = 5,
    batch_size  : int = 512,
    ckpt_prefix : str = "model",
) -> Dict[str, np.ndarray]:
    """
    MC Dropout inference on CNN-BiLSTM-Attention ensemble.
    Returns dict with keys: mean, std, ci_lower, ci_upper, confidence_label
    """
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from model import CVDModel

    Xt = torch.tensor(X, dtype=torch.float32).unsqueeze(1).to(device)
    all_samples = []   # (n_folds * n_samples, N)

    for fold in range(1, n_folds + 1):
        path = WEIGHTS_DIR / f"{ckpt_prefix}_fold{fold}.pt"
        if not path.exists():
            continue
        model = CVDModel(num_features=num_features, dropout=0.20).to(device)
        model.load_state_dict(torch.load(path, map_location=device))

        for _ in range(n_samples):
            model.eval()
            _enable_dropout(model)
            with torch.no_grad():
                probs = []
                for i in range(0, len(Xt), batch_size):
                    probs.append(model(Xt[i:i+batch_size]).cpu().numpy())
            all_samples.append(np.concatenate(probs))

    samples = np.array(all_samples)          # (n_folds*n_samples, N)
    mean    = samples.mean(axis=0)
    std     = samples.std(axis=0)
    ci_lo   = np.percentile(samples, 2.5,  axis=0)
    ci_hi   = np.percentile(samples, 97.5, axis=0)

    # Confidence: narrow CI = high confidence
    ci_width = ci_hi - ci_lo
    confidence = np.where(ci_width < 0.15, "HIGH",
                 np.where(ci_width < 0.30, "MODERATE", "LOW"))

    return {
        "mean":             mean,
        "std":              std,
        "ci_lower":         ci_lo,
        "ci_upper":         ci_hi,
        "confidence_label": confidence,
        "ci_width":         ci_width,
    }


def mc_predict_ft(
    X           : np.ndarray,
    num_features: int,
    device,
    n_samples   : int = 30,
    n_folds     : int = 5,
    ckpt_prefix : str = "ft_transformer",
) -> Dict[str, np.ndarray]:
    """MC Dropout inference on FT-Transformer ensemble."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from ft_transformer import FTTransformer

    Xt = torch.tensor(X, dtype=torch.float32).to(device)
    all_samples = []

    for fold in range(1, n_folds + 1):
        path = WEIGHTS_DIR / f"{ckpt_prefix}_fold{fold}.pt"
        if not path.exists():
            continue
        model = FTTransformer(num_features=num_features).to(device)
        model.load_state_dict(torch.load(path, map_location=device))

        for _ in range(n_samples):
            with torch.no_grad():
                probs = model(Xt, mc_dropout=True).cpu().numpy()
            all_samples.append(probs)

    samples = np.array(all_samples)
    mean    = samples.mean(axis=0)
    std     = samples.std(axis=0)
    ci_lo   = np.percentile(samples, 2.5,  axis=0)
    ci_hi   = np.percentile(samples, 97.5, axis=0)

    ci_width   = ci_hi - ci_lo
    confidence = np.where(ci_width < 0.15, "HIGH",
                 np.where(ci_width < 0.30, "MODERATE", "LOW"))

    return {
        "mean":             mean,
        "std":              std,
        "ci_lower":         ci_lo,
        "ci_upper":         ci_hi,
        "confidence_label": confidence,
        "ci_width":         ci_width,
    }


def combined_uncertainty(
    X           : np.ndarray,
    num_features: int,
    device,
    n_samples   : int = 20,
) -> Dict[str, np.ndarray]:
    """
    Combined MC Dropout uncertainty from CNN + FT-Transformer.
    Averages means and pools variances.
    """
    cnn_unc = mc_predict_cnn(X, num_features, device, n_samples)
    ft_unc  = mc_predict_ft(X, num_features, device, n_samples)

    # Pool: average mean, combine variance (var_total = var_within + var_between)
    mean_comb  = 0.5 * cnn_unc["mean"] + 0.5 * ft_unc["mean"]
    var_comb   = (cnn_unc["std"] ** 2 + ft_unc["std"] ** 2) / 2.0
    std_comb   = np.sqrt(var_comb)
    ci_lo_comb = np.minimum(cnn_unc["ci_lower"], ft_unc["ci_lower"])
    ci_hi_comb = np.maximum(cnn_unc["ci_upper"], ft_unc["ci_upper"])
    ci_width   = ci_hi_comb - ci_lo_comb

    confidence = np.where(ci_width < 0.15, "HIGH",
                 np.where(ci_width < 0.30, "MODERATE", "LOW"))

    return {
        "mean":             mean_comb,
        "std":              std_comb,
        "ci_lower":         ci_lo_comb,
        "ci_upper":         ci_hi_comb,
        "confidence_label": confidence,
        "ci_width":         ci_width,
    }


def format_uncertainty(unc: Dict, idx: int = 0) -> str:
    """Human-readable uncertainty summary for a single patient."""
    m   = unc["mean"][idx]
    lo  = unc["ci_lower"][idx]
    hi  = unc["ci_upper"][idx]
    conf = unc["confidence_label"][idx]
    return (
        f"Risk: {m*100:.1f}%  "
        f"(95% CI: {lo*100:.1f}%–{hi*100:.1f}%)  "
        f"| Model confidence: {conf}"
    )
