"""
preprocess.py — Load, clean, and prepare the CVD dataset.
Uses QuantileTransformer (normal output) for better gradient flow on skewed features.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import QuantileTransformer
import joblib

BASE_DIR   = Path(__file__).resolve().parent.parent
DATA_DIR   = BASE_DIR / "data"
WEIGHTS_DIR = BASE_DIR / "outputs" / "model_weights"
WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)

# Continuous columns normalized at the base stage
CONTINUOUS_COLS = ["age_years", "height", "weight", "ap_hi", "ap_lo"]


def load_and_clean(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path, sep=";")
    df.columns = [c.strip() for c in df.columns]

    df["age_years"] = df["age"] / 365.0

    # Physiologically valid ranges (tighter than before)
    df = df[df["ap_hi"].between(70, 240)]
    df = df[df["ap_lo"].between(40, 150)]
    df = df[df["height"].between(100, 220)]
    df = df[df["weight"].between(30, 200)]
    df = df[df["ap_lo"] < df["ap_hi"]]
    df = df[df["age_years"].between(1, 100)]

    # Remove extreme BP outliers using IQR
    for col in ["ap_hi", "ap_lo"]:
        q1, q3 = df[col].quantile(0.01), df[col].quantile(0.99)
        df = df[df[col].between(q1, q3)]

    df = df.reset_index(drop=True)
    print(f"Rows after cleaning: {len(df)}")
    return df


def normalize_continuous(df: pd.DataFrame, scaler=None, fit: bool = True):
    """QuantileTransformer normalization → Gaussian output. Returns (df, scaler)."""
    if fit:
        scaler = QuantileTransformer(
            output_distribution="normal",
            n_quantiles=min(1000, len(df)),
            random_state=42,
        )
        df = df.copy()
        df[CONTINUOUS_COLS] = scaler.fit_transform(df[CONTINUOUS_COLS])
    else:
        df = df.copy()
        df[CONTINUOUS_COLS] = scaler.transform(df[CONTINUOUS_COLS])
    return df, scaler


def split_and_save(df: pd.DataFrame, test_size: float = 0.20, random_state: int = 42):
    train_df, test_df = train_test_split(
        df, test_size=test_size, stratify=df["cardio"], random_state=random_state
    )
    train_df.to_csv(DATA_DIR / "train.csv", index=False)
    test_df.to_csv(DATA_DIR / "test.csv", index=False)
    print(f"Train: {len(train_df)}  |  Test: {len(test_df)}")
    return train_df, test_df


def run_preprocessing():
    csv_path = DATA_DIR / "cardio_train.csv"
    df = load_and_clean(csv_path)
    df, scaler = normalize_continuous(df, fit=True)
    joblib.dump(scaler, WEIGHTS_DIR / "base_scaler.pkl")
    print("Base scaler (QuantileTransformer) saved.")
    train_df, test_df = split_and_save(df)
    return train_df, test_df, scaler


if __name__ == "__main__":
    run_preprocessing()
