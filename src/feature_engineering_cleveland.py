"""
feature_engineering_cleveland.py — 27-feature matrix for Cleveland/Statlog CVD prediction.

Clinical features engineered from the 13 raw UCI Cleveland columns.
These features map directly to cardiologist diagnostic criteria,
which is why this dataset can achieve AUROC >0.90.

Feature groups:
  - Raw base features (13)
  - Chest pain type flags (2): asymptomatic (highest risk), typical angina
  - Thalassemia flags (2): reversible defect (worst), fixed defect
  - Vessel stenosis flag (1): ca >= 2 (significant multi-vessel disease)
  - Exercise stress test derived (3): hr_reserve, exang×oldpeak, slope×oldpeak
  - Clinical composite score (1)
  - Age-adjusted interaction features (3)
  - Max HR percentage (1)
  - Additional interactions (1)
  Total: 27 features
"""

import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import QuantileTransformer
from pathlib import Path

BASE_DIR    = Path(__file__).resolve().parent.parent
WEIGHTS_DIR = BASE_DIR / "outputs" / "model_weights"

TARGET_COL = "target"

FEATURE_COLS_CLEVELAND = [
    # ── raw base (13) ──────────────────────────────────────────────────────────
    "age", "sex", "cp", "trestbps", "chol",
    "fbs", "restecg", "thalach", "exang",
    "oldpeak", "slope", "ca", "thal",
    # ── chest pain type flags (2) ─────────────────────────────────────────────
    "cp_asymptomatic",      # cp==4: most common in disease, paradoxically
    "cp_typical",           # cp==1: classic angina
    # ── thalassemia flags (2) ─────────────────────────────────────────────────
    "thal_reversible",      # thal==7: reversible defect → worst prognosis
    "thal_fixed",           # thal==6: fixed defect
    # ── vessel stenosis (1) ───────────────────────────────────────────────────
    "high_ca",              # ca >= 2: significant multi-vessel disease
    # ── exercise stress test features (3) ────────────────────────────────────
    "hr_reserve",           # 220 - age - thalach: chronotropic reserve (lower = worse)
    "exang_oldpeak",        # exang × oldpeak: combined exercise test marker
    "slope_oldpeak",        # slope × oldpeak: ST morphology severity
    # ── clinical composite score (1) ──────────────────────────────────────────
    "clinical_risk_score",  # weighted sum of top clinical predictors
    # ── age-interaction features (3) ──────────────────────────────────────────
    "chol_age",             # chol × age / 1000
    "bp_age",               # trestbps × age / 1000
    "age_sex",              # age × sex (male risk amplifier)
    # ── HR percentage (1) ─────────────────────────────────────────────────────
    "max_hr_pct",           # thalach / (220 - age): % of theoretical max HR
    # ── additional (1) ────────────────────────────────────────────────────────
    "fbs_chol",             # fbs × chol / 100: diabetic hypercholesterolaemia
]

# These derived continuous features get QuantileTransformer normalization
_FEAT_CONTINUOUS = [
    "hr_reserve", "exang_oldpeak", "slope_oldpeak",
    "clinical_risk_score", "chol_age", "bp_age",
    "age_sex", "max_hr_pct", "fbs_chol",
]


def apply_feature_engineering_cleveland(
    df: pd.DataFrame,
    feat_scaler=None,
    fit_scaler: bool = True,
) -> pd.DataFrame:
    df = df.copy()

    age      = df["age"].values.astype(float)
    chol     = df["chol"].values.astype(float)
    trestbps = df["trestbps"].values.astype(float)
    thalach  = df["thalach"].values.astype(float)
    exang    = df["exang"].values.astype(float)
    oldpeak  = df["oldpeak"].values.astype(float)
    slope    = df["slope"].values.astype(float)
    ca       = df["ca"].values.astype(float)
    thal     = df["thal"].values.astype(float)
    cp       = df["cp"].values.astype(float)
    sex      = df["sex"].values.astype(float)
    fbs      = df["fbs"].values.astype(float)

    # ── chest pain type flags ─────────────────────────────────────────────────
    df["cp_asymptomatic"] = (cp == 4).astype(float)
    df["cp_typical"]      = (cp == 1).astype(float)

    # ── thalassemia flags ─────────────────────────────────────────────────────
    df["thal_reversible"] = (thal == 7).astype(float)
    df["thal_fixed"]      = (thal == 6).astype(float)

    # ── vessel stenosis ───────────────────────────────────────────────────────
    df["high_ca"] = (ca >= 2).astype(float)

    # ── exercise stress test derived ──────────────────────────────────────────
    df["hr_reserve"]   = (220.0 - age) - thalach        # negative = exceeded max HR
    df["exang_oldpeak"] = exang * oldpeak
    df["slope_oldpeak"] = slope * oldpeak

    # ── clinical composite score (cardiologist-inspired) ──────────────────────
    st_significant = (oldpeak > 2.0).astype(float)
    df["clinical_risk_score"] = (
        df["cp_asymptomatic"]  * 2.0
        + exang                * 1.5
        + st_significant       * 2.0
        + df["high_ca"]        * 2.5
        + df["thal_reversible"]* 2.5
        + df["thal_fixed"]     * 1.5
        + (ca > 0).astype(float) * 1.0
    )

    # ── age-interaction features ──────────────────────────────────────────────
    df["chol_age"]  = chol * age / 1000.0
    df["bp_age"]    = trestbps * age / 1000.0
    df["age_sex"]   = age * sex

    # ── max HR percentage ─────────────────────────────────────────────────────
    df["max_hr_pct"] = thalach / np.maximum(220.0 - age, 1.0)

    # ── fbs × chol ───────────────────────────────────────────────────────────
    df["fbs_chol"] = fbs * chol / 100.0

    # ── normalize continuous engineered features ──────────────────────────────
    feat_vals = df[_FEAT_CONTINUOUS].values.astype(np.float64)
    if fit_scaler:
        feat_scaler = QuantileTransformer(
            output_distribution="normal",
            n_quantiles=min(500, len(df)),
            random_state=42,
        )
        df[_FEAT_CONTINUOUS] = feat_scaler.fit_transform(feat_vals)
        WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(feat_scaler, WEIGHTS_DIR / "feat_scaler_cleveland.pkl")
    else:
        df[_FEAT_CONTINUOUS] = feat_scaler.transform(feat_vals)

    # Ensure all expected columns exist
    for col in FEATURE_COLS_CLEVELAND:
        if col not in df.columns:
            df[col] = 0.0

    keep = FEATURE_COLS_CLEVELAND + ([TARGET_COL] if TARGET_COL in df.columns else [])
    return df[keep]
