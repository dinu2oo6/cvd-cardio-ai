"""
pipeline_cleveland.py — Master runner for CardioSense AI (Cleveland+Statlog primary dataset).

Paper title: "An Ensemble of CNN-BiLSTM-Attention and FT-Transformer with Federated
              Learning, MC Dropout Uncertainty, SHAP, and LLM-Generated Explanations
              for Cardiovascular Risk Prediction"

Run order:
  python src/pipeline_cleveland.py --stage all
  python src/pipeline_cleveland.py --stage day1   # train + ensemble + evaluate
  python src/pipeline_cleveland.py --stage day2   # federated + uncertainty + explainer
  python src/pipeline_cleveland.py --stage train
  python src/pipeline_cleveland.py --stage evaluate
"""

import argparse
import sys
import time
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))


def _banner(msg: str):
    print(f"\n{'='*65}")
    print(f"  {msg}")
    print(f"{'='*65}")


def stage_train():
    _banner("STAGE: Training CNN-BiLSTM-Attention + FT-Transformer (Cleveland, 10-fold)")
    from train_cleveland import run_training_cleveland
    run_training_cleveland()


def stage_ensemble():
    _banner("STAGE: Stacking Ensemble (LGB + XGB + CatBoost, Cleveland)")
    from ensemble_cleveland import build_oof_predictions_cleveland

    WEIGHTS_DIR = BASE_DIR / "outputs" / "model_weights"
    oof_dl = np.load(WEIGHTS_DIR / "cleveland_oof_dl_probs.npy")
    oof_ft = np.load(WEIGHTS_DIR / "cleveland_oof_ft_probs.npy")
    X      = np.load(WEIGHTS_DIR / "cleveland_train_features.npy")
    y      = np.load(WEIGHTS_DIR / "cleveland_train_labels.npy")

    build_oof_predictions_cleveland(X, y, oof_dl, oof_ft, n_trials=100)


def stage_evaluate():
    _banner("STAGE: Evaluation (Cleveland held-out test set)")
    from evaluate_cleveland import run_evaluation_cleveland
    run_evaluation_cleveland()


def stage_federated():
    _banner("STAGE: Federated Learning (FedAvg, 5 hospitals, DP, Cleveland features)")
    from federated import run_federated_training
    from feature_engineering_cleveland import FEATURE_COLS_CLEVELAND

    WEIGHTS_DIR = BASE_DIR / "outputs" / "model_weights"
    X = np.load(WEIGHTS_DIR / "cleveland_train_features.npy")
    y = np.load(WEIGHTS_DIR / "cleveland_train_labels.npy")

    run_federated_training(
        X, y,
        feat_names   = FEATURE_COLS_CLEVELAND,
        num_features = X.shape[1],
        n_rounds     = 20,
        local_epochs = 5,
        dp_sigma     = 0.001,
    )


def stage_uncertainty():
    _banner("STAGE: MC Dropout Uncertainty (Cleveland)")
    import json
    import torch
    from uncertainty import mc_predict_cnn, mc_predict_ft
    from feature_engineering_cleveland import FEATURE_COLS_CLEVELAND

    REPORTS_DIR = BASE_DIR / "outputs" / "reports"
    WEIGHTS_DIR = BASE_DIR / "outputs" / "model_weights"

    X_test = np.load(WEIGHTS_DIR / "cleveland_X_test.npy")
    device = torch.device("cpu")

    print("Running MC Dropout (30 samples × 10 folds) …")

    cnn_unc = mc_predict_cnn(
        X_test, X_test.shape[1], device, n_samples=30, n_folds=10,
        ckpt_prefix="cleveland_cnn",
    )
    ft_unc = mc_predict_ft(
        X_test, X_test.shape[1], device, n_samples=30, n_folds=10,
        ckpt_prefix="cleveland_ft",
    )

    mean_comb = 0.5 * cnn_unc["mean"] + 0.5 * ft_unc["mean"]
    ci_lo     = np.minimum(cnn_unc["ci_lower"], ft_unc["ci_lower"])
    ci_hi     = np.maximum(cnn_unc["ci_upper"], ft_unc["ci_upper"])
    ci_width  = ci_hi - ci_lo
    confidence = np.where(ci_width < 0.15, "HIGH",
                 np.where(ci_width < 0.30, "MODERATE", "LOW"))

    unc_out = {
        "mean":       mean_comb.tolist(),
        "ci_lower":   ci_lo.tolist(),
        "ci_upper":   ci_hi.tolist(),
        "ci_width":   ci_width.tolist(),
        "confidence": confidence.tolist(),
    }
    out = REPORTS_DIR / "cleveland_uncertainty_results.json"
    with open(out, "w") as f:
        json.dump(unc_out, f)

    for i in range(min(5, len(X_test))):
        print(f"  Patient {i}: {mean_comb[i]*100:.1f}%  "
              f"(95% CI: {ci_lo[i]*100:.1f}%–{ci_hi[i]*100:.1f}%)  "
              f"| Confidence: {confidence[i]}")
    print(f"\nUncertainty results → {out}")


def stage_explainer():
    _banner("STAGE: LLM Clinical Explanations (Cleveland)")
    from llm_explainer_cleveland import run_llm_explainer
    run_llm_explainer()


def stage_shap():
    _banner("STAGE: SHAP Feature Importance (Cleveland)")
    from explainer_cleveland import run_explainer_cleveland
    run_explainer_cleveland()


STAGE_MAP = {
    "train":       stage_train,
    "ensemble":    stage_ensemble,
    "evaluate":    stage_evaluate,
    "federated":   stage_federated,
    "uncertainty": stage_uncertainty,
    "explainer":   stage_explainer,
    "shap":        stage_shap,
}

DAY_GROUPS = {
    "day1": ["train", "ensemble", "evaluate"],
    "day2": ["federated", "uncertainty", "explainer"],
    "day3": ["shap"],
    "all":  list(STAGE_MAP.keys()),
    "quick": ["train", "evaluate"],
}


def main():
    parser = argparse.ArgumentParser(
        description="CardioSense AI — Cleveland+Statlog Pipeline"
    )
    parser.add_argument(
        "--stage", default="day1",
        choices=list(DAY_GROUPS.keys()) + list(STAGE_MAP.keys()),
    )
    parser.add_argument("--skip", nargs="*", default=[])
    args = parser.parse_args()

    stages = DAY_GROUPS.get(args.stage, [args.stage])
    stages = [s for s in stages if s not in args.skip]

    print(f"\nCardioSense AI — Cleveland Pipeline — Stages: {stages}")
    t0 = time.time()

    for stage in stages:
        t1 = time.time()
        STAGE_MAP[stage]()
        print(f"  [{stage}] done in {(time.time()-t1)/60:.1f} min")

    print(f"\nTotal time: {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
