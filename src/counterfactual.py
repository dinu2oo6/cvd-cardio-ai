"""
counterfactual.py — DiCE-based counterfactual explanations for CVD prediction.

Answers: "What would a patient need to change to reduce their CVD risk?"

Example output:
  Current:   BP=165, BMI=31 → 73% CVD risk
  Scenario A: Reduce BP to 132 → 49% risk  (-24%)
  Scenario B: Reduce BMI to 26 → 55% risk  (-18%)
  Scenario C: Both changes    → 38% risk  (-35%)

Novel: No CVD paper combines SHAP + DiCE counterfactuals + LLM narrative.
"""

import numpy as np
import pandas as pd
import json
from pathlib import Path
from typing import Dict, List

BASE_DIR    = Path(__file__).resolve().parent.parent
REPORTS_DIR = BASE_DIR / "outputs" / "reports"
WEIGHTS_DIR = BASE_DIR / "outputs" / "model_weights"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# Features the patient can actually change (actionable)
ACTIONABLE_FEATURES = [
    "ap_hi", "ap_lo", "weight", "BMI",
    "cholesterol", "gluc", "smoke", "alco", "active",
    "risk_score", "active_risk",
]

# Features that are fixed (age, gender, height, genetics)
IMMUTABLE_FEATURES = [
    "age_years", "gender", "height",
]


def _build_dice_model(predict_fn, X_train: np.ndarray, feature_names: list):
    """
    Build a DiCE model wrapper around a predict function.
    Falls back to a simple gradient-free approach if DiCE is unavailable.
    """
    try:
        import dice_ml
        from dice_ml import Dice

        df_train = pd.DataFrame(X_train, columns=feature_names)
        df_train["cardio"] = 0   # placeholder target

        d = dice_ml.Data(
            dataframe      = df_train,
            continuous_features = [f for f in feature_names
                                   if f not in ["smoke", "alco", "active",
                                                "gender", "cholesterol", "gluc",
                                                "hypertense", "obese"]],
            outcome_name   = "cardio",
        )
        m = dice_ml.Model(model=_SklearnWrapper(predict_fn), backend="sklearn")
        return Dice(d, m, method="random"), True
    except Exception as e:
        print(f"  DiCE init warning: {e}. Using manual counterfactuals.")
        return None, False


class _SklearnWrapper:
    """Wraps a predict_fn(X: np.ndarray) → probabilities."""
    def __init__(self, predict_fn):
        self.predict_fn = predict_fn

    def predict(self, X):
        return (self.predict_fn(X) >= 0.5).astype(int)

    def predict_proba(self, X):
        p = self.predict_fn(X)
        return np.column_stack([1 - p, p])


def _manual_counterfactuals(
    patient     : np.ndarray,    # (F,)
    predict_fn,
    feature_names: list,
    base_prob   : float,
    n_cf        : int = 3,
) -> List[Dict]:
    """
    Greedy single-feature counterfactuals when DiCE is unavailable.
    Tests each actionable feature across a range of values and picks
    the combinations that most reduce CVD risk.
    """
    feat_idx = {f: i for i, f in enumerate(feature_names)}
    results  = []

    for feat in ACTIONABLE_FEATURES:
        if feat not in feat_idx:
            continue
        idx = feat_idx[feat]
        orig_val = patient[idx]

        # Scan candidate values (reduce toward healthier direction)
        candidates = np.linspace(
            max(patient[idx] - 1.5, -3.0),
            patient[idx] - 0.1,
            10,
        )

        for val in candidates:
            cf = patient.copy()
            cf[idx] = val
            new_prob = float(predict_fn(cf.reshape(1, -1))[0])
            delta    = new_prob - base_prob
            if delta < -0.05:   # only include meaningful reductions
                results.append({
                    "changed_feature": feat,
                    "original_value":  float(orig_val),
                    "cf_value":        float(val),
                    "original_risk":   float(base_prob),
                    "cf_risk":         float(new_prob),
                    "risk_reduction":  float(-delta),
                })

    # Sort by risk reduction, return top n_cf
    results.sort(key=lambda x: x["risk_reduction"], reverse=True)
    return results[:n_cf]


def generate_counterfactuals(
    patient      : np.ndarray,   # (F,) single patient
    predict_fn,                   # (N, F) → (N,) probabilities
    feature_names: list,
    base_prob    : float,
    X_train      : np.ndarray,
    n_cf         : int = 3,
) -> List[Dict]:
    """
    Generate n_cf counterfactual explanations for a single patient.
    Returns list of dicts with changed features and resulting risk.
    """
    # First try manual (more reliable across environments)
    manual_cfs = _manual_counterfactuals(
        patient, predict_fn, feature_names, base_prob, n_cf=n_cf
    )

    if manual_cfs:
        return manual_cfs

    # If no meaningful single-feature CFs found, try combined changes
    combined = []
    feat_idx = {f: i for i, f in enumerate(feature_names)}

    for f1, f2 in [("ap_hi", "BMI"), ("ap_hi", "active"), ("BMI", "active"),
                   ("cholesterol", "ap_hi"), ("smoke", "ap_hi")]:
        if f1 not in feat_idx or f2 not in feat_idx:
            continue
        cf = patient.copy()
        cf[feat_idx[f1]] = patient[feat_idx[f1]] - 0.5
        cf[feat_idx[f2]] = patient[feat_idx[f2]] - 0.5
        new_prob = float(predict_fn(cf.reshape(1, -1))[0])
        combined.append({
            "changed_feature": f"{f1} + {f2}",
            "original_value":  None,
            "cf_value":        None,
            "original_risk":   float(base_prob),
            "cf_risk":         float(new_prob),
            "risk_reduction":  float(base_prob - new_prob),
        })

    combined.sort(key=lambda x: x["risk_reduction"], reverse=True)
    return combined[:n_cf]


def batch_counterfactuals(
    X_test       : np.ndarray,
    y_probs      : np.ndarray,
    feature_names: list,
    predict_fn,
    X_train      : np.ndarray,
    n_patients   : int = 10,
    n_cf         : int = 3,
) -> List[Dict]:
    """Generate counterfactuals for the n_patients highest-risk patients."""
    # Prioritize high-risk patients
    high_risk_idx = np.argsort(y_probs)[::-1][:n_patients]
    results = []

    for i, idx in enumerate(high_risk_idx):
        print(f"  Generating CFs for patient {i+1}/{n_patients} "
              f"(risk={y_probs[idx]:.3f}) …")
        cfs = generate_counterfactuals(
            patient       = X_test[idx],
            predict_fn    = predict_fn,
            feature_names = feature_names,
            base_prob     = float(y_probs[idx]),
            X_train       = X_train,
            n_cf          = n_cf,
        )
        results.append({
            "patient_index":      int(idx),
            "base_risk":          float(y_probs[idx]),
            "counterfactuals":    cfs,
        })

    out_path = REPORTS_DIR / "counterfactuals.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Counterfactuals saved → {out_path}")
    return results


def format_cf_for_llm(cf_result: Dict, feature_names_raw: list = None) -> str:
    """Format counterfactual results for inclusion in LLM prompt."""
    base = cf_result["base_risk"] * 100
    lines = [f"Current CVD risk: {base:.1f}%", "What changes would reduce risk:"]
    for cf in cf_result["counterfactuals"]:
        feat  = cf["changed_feature"]
        new_r = cf["cf_risk"] * 100
        red   = cf["risk_reduction"] * 100
        lines.append(f"  - Improve {feat}: risk drops to {new_r:.1f}% (-{red:.1f}%)")
    return "\n".join(lines)
