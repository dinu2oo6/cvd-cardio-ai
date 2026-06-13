"""
preprocess_cleveland.py — Load, clean, and combine UCI Cleveland + Statlog datasets.

Cleveland:  303 rows, comma-sep, target 0-4 (binarize to 0 vs >=1), has "?" in ca/thal
Statlog:    270 rows, space-sep, target 1=absent/2=present  (binarize to 0/1)
Combined:  ~567 clean samples with 13 real clinical features.

Why Cleveland beats Kaggle:
  - Real cholesterol mg/dL (not 1/2/3)
  - ECG results, fluoroscopy vessel count, nuclear stress test (thal)
  - Exercise test outputs (thalach, exang, oldpeak, slope)
  - These are the exact features cardiologists use for diagnosis
"""

import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import QuantileTransformer

BASE_DIR    = Path(__file__).resolve().parent.parent
DATA_DIR    = BASE_DIR / "data"
WEIGHTS_DIR = BASE_DIR / "outputs" / "model_weights"
WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)

COLS = [
    "age", "sex", "cp", "trestbps", "chol",
    "fbs", "restecg", "thalach", "exang",
    "oldpeak", "slope", "ca", "thal", "target",
]

CONTINUOUS_COLS_CLEVELAND = [
    "age", "trestbps", "chol", "thalach", "oldpeak",
]


def load_cleveland(csv_path: Path = None) -> pd.DataFrame:
    if csv_path is None:
        csv_path = DATA_DIR / "cleveland.csv"

    df = pd.read_csv(csv_path, sep=",", header=None, names=COLS, na_values="?")
    df = df.dropna().reset_index(drop=True)

    # Binarize: 0 = no disease, 1-4 = disease
    df["target"] = (df["target"] > 0).astype(int)

    # Physiological sanity filters
    df = df[df["age"].between(20, 85)]
    df = df[df["trestbps"].between(80, 220)]
    df = df[df["chol"].between(100, 600)]
    df = df[df["thalach"].between(60, 220)]
    df = df.reset_index(drop=True)

    df["source"] = "cleveland"
    print(f"Cleveland: {len(df)} rows  |  pos rate: {df['target'].mean():.3f}")
    return df


def load_statlog(csv_path: Path = None) -> pd.DataFrame:
    if csv_path is None:
        csv_path = DATA_DIR / "statlog_heart.csv"

    df = pd.read_csv(csv_path, sep=r"\s+", header=None, names=COLS, na_values="?")
    df = df.dropna().reset_index(drop=True)

    # Statlog: 1=absent → 0,  2=present → 1
    df["target"] = (df["target"] == 2).astype(int)

    # Physiological sanity
    df = df[df["age"].between(20, 85)]
    df = df[df["trestbps"].between(80, 220)]
    df = df[df["chol"].between(100, 600)]
    df = df[df["thalach"].between(60, 220)]
    df = df.reset_index(drop=True)

    df["source"] = "statlog"
    print(f"Statlog:   {len(df)} rows  |  pos rate: {df['target'].mean():.3f}")
    return df


def combine_datasets(cleveland_df: pd.DataFrame, statlog_df: pd.DataFrame) -> pd.DataFrame:
    combined = pd.concat([cleveland_df, statlog_df], ignore_index=True)
    combined = combined.drop(columns=["source"]).reset_index(drop=True)
    print(f"Combined:  {len(combined)} rows  |  pos rate: {combined['target'].mean():.3f}")
    return combined


def normalize_continuous(df: pd.DataFrame, scaler=None, fit: bool = True):
    df = df.copy()
    if fit:
        scaler = QuantileTransformer(
            output_distribution="normal",
            n_quantiles=min(500, len(df)),
            random_state=42,
        )
        df[CONTINUOUS_COLS_CLEVELAND] = scaler.fit_transform(df[CONTINUOUS_COLS_CLEVELAND])
        joblib.dump(scaler, WEIGHTS_DIR / "base_scaler_cleveland.pkl")
    else:
        df[CONTINUOUS_COLS_CLEVELAND] = scaler.transform(df[CONTINUOUS_COLS_CLEVELAND])
    return df, scaler


def split_and_save(df: pd.DataFrame, test_size: float = 0.20, random_state: int = 42):
    train_df, test_df = train_test_split(
        df, test_size=test_size, stratify=df["target"], random_state=random_state
    )
    train_df.to_csv(DATA_DIR / "cleveland_train.csv", index=False)
    test_df.to_csv(DATA_DIR / "cleveland_test.csv", index=False)
    print(f"Train: {len(train_df)}  |  Test: {len(test_df)}")
    return train_df, test_df


def run_preprocessing():
    cleveland_df = load_cleveland()
    statlog_df   = load_statlog()
    combined     = combine_datasets(cleveland_df, statlog_df)

    combined, scaler = normalize_continuous(combined, fit=True)
    print("Base scaler saved.")

    train_df, test_df = split_and_save(combined)
    return train_df, test_df, scaler


if __name__ == "__main__":
    run_preprocessing()
