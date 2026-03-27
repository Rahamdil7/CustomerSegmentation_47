"""
preprocess.py
-------------
Loads the customer dataset, encodes categorical features, selects
the 4 features required for clustering, and standardises them.
"""

import os
import sys
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

# Allow running this file directly during development
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


FEATURE_COLS = ["Gender_Encoded", "Age", "Annual Income (k$)", "Spending Score (1-100)"]


def load_and_preprocess(csv_path: str):
    """
    Load CSV, encode Gender, standardise features.

    Parameters
    ----------
    csv_path : str
        Absolute or relative path to mall_customers.csv.

    Returns
    -------
    df : pd.DataFrame
        Original dataframe with Gender_Encoded column added.
    X_scaled : np.ndarray
        Standardised feature matrix (n_samples × 4).
    scaler : StandardScaler
        Fitted scaler (used later for inverse transforms if needed).
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Dataset not found at: {csv_path}")

    df = pd.read_csv(csv_path)

    # ── Encode Gender ──────────────────────────────────────────────────────────
    df["Gender_Encoded"] = df["Gender"].map({"Male": 0, "Female": 1})

    # ── Feature Selection ──────────────────────────────────────────────────────
    X = df[FEATURE_COLS].values.astype(float)

    # ── Standardisation ────────────────────────────────────────────────────────
    # K-Means uses Euclidean distance so all features must be on the same scale.
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    print("[Preprocess] Dataset loaded successfully.")
    print(f"             Shape        : {df.shape}")
    print(f"             Features used: {FEATURE_COLS}")
    print(f"             Null values  : {df.isnull().sum().sum()}\n")

    return df, X_scaled, scaler


if __name__ == "__main__":
    path = os.path.join(os.path.dirname(__file__), "..", "data", "mall_customers.csv")
    df, X_scaled, scaler = load_and_preprocess(path)
    print(pd.DataFrame(X_scaled, columns=FEATURE_COLS).describe().round(3))
