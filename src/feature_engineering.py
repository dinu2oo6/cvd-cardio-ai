"""
feature_engineering.py — 24-feature matrix for CVD prediction.

All features are computed on RAW values (before normalization) for correctness,
then continuous features are normalized via QuantileTransformer.

New vs previous (20→24): + chol_age, bp_bmi, active_risk, smoke_age
"""

import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import QuantileTransformer
from pathlib import Path

BASE_DIR    = Path(__file__).resolve().parent.parent
WEIGHTS_DIR = BASE_DIR / "outputs" / "model_weights"

# ── feature registry ──────────────────────────────────────────────────────────
FEATURE_COLS = [
    # Base vitals (normalized by base_scaler)
    "age_years", "gender", "height", "weight",
    "ap_hi", "ap_lo",
    # Lifestyle
    "cholesterol", "gluc", "smoke", "alco", "active",
    # Derived continuous (normalized by feat_scaler)
    "BMI", "blood_diff", "MAP", "age_hypertense",
    "chol_age", "bp_bmi", "smoke_age",
    # Binary flags / ordinal (no scaling needed)
    "obese", "hypertense",
    "bp_category", "bmi_category",
    "risk_score", "active_risk",
]

TARGET_COL = "cardio"

# Continuous features scaled by the secondary feat_scaler
_FEAT_CONTINUOUS = [
    "BMI", "blood_diff", "MAP",
    "age_hypertense", "chol_age", "bp_bmi", "smoke_age",
]


# ── helpers ───────────────────────────────────────────────────────────────────

def _get_raw_hw(df: pd.DataFrame):
    """
    Recover raw height (cm) and weight (kg).
    Handles both raw and QuantileTransformer-normalized inputs by using
    inverse_transform from the saved base_scaler.
    """
    base_scaler_path = WEIGHTS_DIR / "base_scaler.pkl"
    if base_scaler_path.exists():
        base_scaler = joblib.load(base_scaler_path)
        # base_scaler fitted on [age_years, height, weight, ap_hi, ap_lo]
        dummy = np.zeros((len(df), 5), dtype=np.float64)
        dummy[:, 1] = df["height"].values
        dummy[:, 2] = df["weight"].values
        raw = base_scaler.inverse_transform(dummy)
        height_cm = raw[:, 1]
        weight_kg = raw[:, 2]
    else:
        # Data is still raw (called before normalization)
        height_cm = df["height"].values.astype(float)
        weight_kg = df["weight"].values.astype(float)
    return height_cm, weight_kg


def _get_raw_bp(df: pd.DataFrame):
    """Recover raw ap_hi (mmHg) and ap_lo (mmHg) via inverse_transform."""
    base_scaler_path = WEIGHTS_DIR / "base_scaler.pkl"
    if base_scaler_path.exists():
        base_scaler = joblib.load(base_scaler_path)
        dummy = np.zeros((len(df), 5), dtype=np.float64)
        dummy[:, 3] = df["ap_hi"].values
        dummy[:, 4] = df["ap_lo"].values
        raw = base_scaler.inverse_transform(dummy)
        return raw[:, 3], raw[:, 4]
    return df["ap_hi"].values.astype(float), df["ap_lo"].values.astype(float)


def _get_raw_age(df: pd.DataFrame):
    """Recover raw age_years via inverse_transform."""
    base_scaler_path = WEIGHTS_DIR / "base_scaler.pkl"
    if base_scaler_path.exists():
        base_scaler = joblib.load(base_scaler_path)
        dummy = np.zeros((len(df), 5), dtype=np.float64)
        dummy[:, 0] = df["age_years"].values
        raw = base_scaler.inverse_transform(dummy)
        return raw[:, 0]
    return df["age_years"].values.astype(float)


def _bp_category_raw(ap_hi_raw: np.ndarray, ap_lo_raw: np.ndarray) -> np.ndarray:
    """AHA BP category on raw mmHg values."""
    cat = np.zeros(len(ap_hi_raw), dtype=float)
    cat[(ap_hi_raw >= 120) | (ap_lo_raw >= 80)]  = 1.0
    cat[(ap_hi_raw >= 130) | (ap_lo_raw >= 85)]  = 2.0
    cat[(ap_hi_raw >= 140) | (ap_lo_raw >= 90)]  = 3.0
    return cat / 3.0


def _bmi_category(bmi: np.ndarray) -> np.ndarray:
    cat = np.ones(len(bmi), dtype=float)
    cat[bmi < 18.5] = 0.0
    cat[bmi >= 25.0] = 2.0
    cat[bmi >= 30.0] = 3.0
    return cat / 3.0


# ── main entry-point ──────────────────────────────────────────────────────────

def apply_feature_engineering(
    df: pd.DataFrame,
    feat_scaler=None,
    fit_scaler: bool = True,
) -> pd.DataFrame:
    df = df.copy()

    # Recover raw physical values for correct feature computation
    height_cm, weight_kg = _get_raw_hw(df)
    ap_hi_raw, ap_lo_raw = _get_raw_bp(df)
    age_raw              = _get_raw_age(df)

    height_m = np.where(height_cm > 3, height_cm / 100.0, height_cm)

    # ── 1. BMI ────────────────────────────────────────────────────────────────
    bmi = weight_kg / (height_m ** 2)
    df["BMI"] = bmi

    # ── 2. Blood-pressure derived ─────────────────────────────────────────────
    df["blood_diff"] = ap_hi_raw - ap_lo_raw
    # Cap outliers
    bd_upper = np.percentile(df["blood_diff"], 99.5)
    df["blood_diff"] = df["blood_diff"].clip(upper=bd_upper)

    df["MAP"] = (2.0 * ap_lo_raw + ap_hi_raw) / 3.0

    # ── 3. Binary flags (computed on raw values) ──────────────────────────────
    df["hypertense"]   = ((ap_hi_raw >= 140) | (ap_lo_raw >= 90)).astype(float)
    df["obese"]        = (bmi >= 30.0).astype(float)
    df["bp_category"]  = _bp_category_raw(ap_hi_raw, ap_lo_raw)
    df["bmi_category"] = _bmi_category(bmi)

    # ── 4. Interaction features ───────────────────────────────────────────────
    df["age_hypertense"] = age_raw * df["hypertense"]

    df["risk_score"] = (
        df["hypertense"] * 3.0
        + (df["cholesterol"] - 1.0)
        + (df["gluc"] - 1.0)
        + df["smoke"]
        + df["obese"]
        + (1.0 - df["active"])
    ).clip(0, 10) / 10.0

    df["active_risk"] = (1.0 - df["active"]) * df["risk_score"]

    # ── 5. NEW interaction features (novelty) ─────────────────────────────────
    df["chol_age"]  = df["cholesterol"] * age_raw          # cholesterol × age
    df["bp_bmi"]    = ap_hi_raw * bmi                      # systolic BP × BMI
    df["smoke_age"] = df["smoke"] * age_raw                # smoker × age

    # ── 6. Normalize new continuous features ─────────────────────────────────
    feat_cont = df[_FEAT_CONTINUOUS].values.astype(np.float64)

    if fit_scaler:
        feat_scaler = QuantileTransformer(
            output_distribution="normal",
            n_quantiles=min(1000, len(df)),
            random_state=42,
        )
        feat_cont_scaled = feat_scaler.fit_transform(feat_cont)
        WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(feat_scaler, WEIGHTS_DIR / "feat_scaler.pkl")
    else:
        feat_cont_scaled = feat_scaler.transform(feat_cont)

    df[_FEAT_CONTINUOUS] = feat_cont_scaled

    # Ensure all expected columns exist
    for col in FEATURE_COLS:
        if col not in df.columns:
            df[col] = 0.0

    keep = FEATURE_COLS + ([TARGET_COL] if TARGET_COL in df.columns else [])
    return df[keep]
