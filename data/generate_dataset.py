"""
generate_dataset.py
-------------------
Generates a synthetic mall customer dataset and saves it to
data/mall_customers.csv. Run this script once to create the dataset,
or import generate_dataset() from other modules.
"""

import numpy as np
import pandas as pd
import os

def generate_dataset(n_samples: int = 200, random_state: int = 42) -> pd.DataFrame:
    """
    Create a realistic synthetic customer dataset.

    Parameters
    ----------
    n_samples : int
        Number of customer records to generate (default 200).
    random_state : int
        Seed for reproducibility.

    Returns
    -------
    pd.DataFrame with columns:
        CustomerID, Gender, Age, Annual Income (k$), Spending Score (1-100)
    """
    rng = np.random.default_rng(random_state)

    customer_ids = np.arange(1, n_samples + 1)

    # Gender — roughly balanced
    genders = rng.choice(["Male", "Female"], size=n_samples, p=[0.44, 0.56])

    # Age — skewed young-adult distribution (18 – 70)
    ages = rng.integers(18, 71, size=n_samples)

    # Annual Income (k$) — 15 to 137 k$
    incomes = rng.integers(15, 138, size=n_samples)

    # Spending Score — 1 to 99
    # Younger customers with higher income tend to spend more
    base_score = (
        40
        + (70 - ages) * 0.4          # younger → higher score
        + (incomes - 75) * 0.15       # richer → slightly higher score
        + rng.normal(0, 12, n_samples)
    )
    spending_scores = np.clip(base_score, 1, 99).astype(int)

    df = pd.DataFrame({
        "CustomerID":           customer_ids,
        "Gender":               genders,
        "Age":                  ages,
        "Annual Income (k$)":   incomes,
        "Spending Score (1-100)": spending_scores
    })

    return df


if __name__ == "__main__":
    out_path = os.path.join(os.path.dirname(__file__), "mall_customers.csv")
    df = generate_dataset()
    df.to_csv(out_path, index=False)
    print(f"Dataset saved → {out_path}")
    print(df.head(10).to_string(index=False))
    print(f"\nShape: {df.shape}")
