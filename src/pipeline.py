"""
pipeline.py — Master runner for the CardioSense AI v2 full pipeline.

Run order (3-day schedule):
  DAY 1: preprocess → train → ensemble_build → evaluate
  DAY 2: federated → uncertainty → counterfactual → explainer
  DAY 3: external_validate → ablation → (notebook for paper figures)

Usage:
  python src/pipeline.py --stage all
  python src/pipeline.py --stage day1
  python src/pipeline.py --stage day2
  python src/pipeline.py --stage day3
  python src/pipeline.py --stage train_only
  python src/pipeline.py --stage evaluate_only
"""

import argparse
import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))


def _banner(msg: str):
    print(f"\n{'='*60}")
    print(f"  {msg}")
    print(f"{'='*60}")


def stage_train():
    _banner("STAGE: Training CNN-BiLSTM + FT-Transformer (5-fold)")
    from train import run_training
    run_training()


def stage_ensemble():
    _banner("STAGE: Building Stacked Ensemble (LGB + XGB + CatBoost)")
    import numpy as np
    from pathlib import Path
    from ensemble import build_oof_predictions

    WEIGHTS_DIR = BASE_DIR / "outputs" / "model_weights"
    oof_dl = np.load(WEIGHTS_DIR / "oof_dl_probs.npy")
    oof_ft = np.load(WEIGHTS_DIR / "oof_ft_probs.npy")
    X      = np.load(WEIGHTS_DIR / "train_features.npy")
    y      = np.load(WEIGHTS_DIR / "train_labels.npy")

    build_oof_predictions(
        X, y, oof_dl, oof_ft,
        n_trials_lgb=40, n_trials_xgb=40,
    )


def stage_evaluate():
    _banner("STAGE: Full Evaluation (metrics + plots + calibration + bootstrap CIs)")
    from evaluate import run_evaluation
    run_evaluation()


def stage_federated():
    _banner("STAGE: Federated Learning (FedAvg, 5 virtual hospitals, DP)")
    import numpy as np
    from pathlib import Path
    from federated import run_federated_training
    from feature_engineering import FEATURE_COLS

    WEIGHTS_DIR = BASE_DIR / "outputs" / "model_weights"
    X = np.load(WEIGHTS_DIR / "train_features.npy")
    y = np.load(WEIGHTS_DIR / "train_labels.npy")

    run_federated_training(
        X, y,
        feat_names   = FEATURE_COLS,
        num_features = X.shape[1],
        n_rounds     = 20,
        local_epochs = 5,
        dp_sigma     = 0.001,
    )


def stage_uncertainty():
    _banner("STAGE: MC Dropout Uncertainty Quantification")
    import numpy as np
    import json
    from pathlib import Path
    from uncertainty import combined_uncertainty, format_uncertainty

    REPORTS_DIR = BASE_DIR / "outputs" / "reports"
    X_test = np.load(REPORTS_DIR / "X_test.npy")

    import torch
    def _get_device():
        if torch.cuda.is_available():         return torch.device("cuda")
        if torch.backends.mps.is_available(): return torch.device("mps")
        return torch.device("cpu")

    device = _get_device()
    print("Running MC Dropout (20 samples × 5 folds) …")
    unc = combined_uncertainty(X_test, X_test.shape[1], device, n_samples=20)

    # Save
    unc_out = {
        "mean":       unc["mean"].tolist(),
        "std":        unc["std"].tolist(),
        "ci_lower":   unc["ci_lower"].tolist(),
        "ci_upper":   unc["ci_upper"].tolist(),
        "ci_width":   unc["ci_width"].tolist(),
        "confidence": unc["confidence_label"].tolist(),
    }
    out = REPORTS_DIR / "uncertainty_results.json"
    with open(out, "w") as f:
        json.dump(unc_out, f)

    # Print a sample
    for i in range(min(5, len(X_test))):
        print(f"  Patient {i}: {format_uncertainty(unc, i)}")
    print(f"\nUncertainty results saved → {out}")


def stage_counterfactual():
    _banner("STAGE: DiCE Counterfactual Explanations")
    import numpy as np
    import joblib
    from pathlib import Path
    from counterfactual import batch_counterfactuals
    from feature_engineering import FEATURE_COLS

    REPORTS_DIR = BASE_DIR / "outputs" / "reports"
    WEIGHTS_DIR = BASE_DIR / "outputs" / "model_weights"

    X_test  = np.load(REPORTS_DIR / "X_test.npy")
    y_probs = np.load(REPORTS_DIR / "test_probs.npy")
    X_train = np.load(WEIGHTS_DIR / "train_features.npy")

    import torch
    def _get_device():
        if torch.cuda.is_available():         return torch.device("cuda")
        if torch.backends.mps.is_available(): return torch.device("mps")
        return torch.device("cpu")
    device = _get_device()

    from model import CVDModel
    from ft_transformer import FTTransformer

    # Build predict_fn (CNN ensemble)
    num_features = X_test.shape[1]
    models = []
    for fold in range(1, 6):
        path = WEIGHTS_DIR / f"model_fold{fold}.pt"
        if path.exists():
            m = CVDModel(num_features=num_features, dropout=0.0).to(device)
            m.load_state_dict(torch.load(path, map_location=device))
            m.eval()
            models.append(m)

    def predict_fn(X: np.ndarray) -> np.ndarray:
        Xt = torch.tensor(X.astype(np.float32)).unsqueeze(1).to(device)
        with torch.no_grad():
            probs = [m(Xt).cpu().numpy() for m in models]
        return np.mean(probs, axis=0)

    batch_counterfactuals(
        X_test, y_probs, FEATURE_COLS, predict_fn, X_train,
        n_patients=15, n_cf=3,
    )


def stage_explainer():
    _banner("STAGE: LLM Clinical Explanations (counterfactual-aware)")
    from llm_explainer import run_llm_explainer
    run_llm_explainer()


def stage_external_validate():
    _banner("STAGE: External Validation (UCI Cleveland + Statlog)")
    from external_validate import run_external_validation
    run_external_validation()


def stage_ablation():
    _banner("STAGE: Ablation Study")
    from ablation import run_ablation
    run_ablation()


# ── CLI ───────────────────────────────────────────────────────────────────────

STAGE_MAP = {
    "train":             stage_train,
    "ensemble":          stage_ensemble,
    "evaluate":          stage_evaluate,
    "federated":         stage_federated,
    "uncertainty":       stage_uncertainty,
    "counterfactual":    stage_counterfactual,
    "explainer":         stage_explainer,
    "external_validate": stage_external_validate,
    "ablation":          stage_ablation,
}

DAY_GROUPS = {
    "day1": ["train", "ensemble", "evaluate"],
    "day2": ["federated", "uncertainty", "counterfactual", "explainer"],
    "day3": ["external_validate", "ablation"],
    "all":  list(STAGE_MAP.keys()),
    "train_only":    ["train"],
    "evaluate_only": ["evaluate"],
    "quick":         ["train", "evaluate"],
}


def main():
    parser = argparse.ArgumentParser(description="CardioSense AI v2 Pipeline")
    parser.add_argument(
        "--stage", default="day1",
        choices=list(DAY_GROUPS.keys()) + list(STAGE_MAP.keys()),
        help="Which stage(s) to run"
    )
    parser.add_argument("--skip", nargs="*", default=[],
                        help="Stage names to skip")
    args = parser.parse_args()

    stages = DAY_GROUPS.get(args.stage, [args.stage])
    stages = [s for s in stages if s not in args.skip]

    print(f"\nCardioSense AI v2 — Running stages: {stages}")
    t0 = time.time()

    for stage in stages:
        t1 = time.time()
        STAGE_MAP[stage]()
        print(f"  [{stage}] done in {(time.time()-t1)/60:.1f} min")

    print(f"\nTotal time: {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
