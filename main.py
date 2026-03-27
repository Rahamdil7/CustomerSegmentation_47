"""
main.py
-------
Entry point for the Customer Segmentation project.

Pipeline
--------
1. Generate dataset (if not already present)
2. Load & preprocess data
3. Run K-Means clustering (Elbow Method + fit)
4. Generate and save all visualisation plots
5. Print cluster summary statistics
"""

import os
import sys
import pandas as pd
import numpy as np

# ── Path setup so we can import src.* ─────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from data.generate_dataset import generate_dataset
from src.preprocess import load_and_preprocess
from src.clustering import run_clustering
from src.visualize import generate_all_plots

# ── Paths ──────────────────────────────────────────────────────────────────────
DATA_PATH   = os.path.join(BASE_DIR, "data", "mall_customers.csv")
OUTPUT_DIR  = os.path.join(BASE_DIR, "outputs")


def ensure_dataset():
    """Generate the CSV if it does not already exist."""
    if not os.path.exists(DATA_PATH):
        print("[Main] Dataset not found. Generating …")
        df = generate_dataset()
        df.to_csv(DATA_PATH, index=False)
        print(f"[Main] Dataset saved to {DATA_PATH}\n")
    else:
        print(f"[Main] Dataset found at {DATA_PATH}\n")


def print_cluster_summary(df: pd.DataFrame, labels: np.ndarray):
    """Print a readable summary table for each cluster."""
    df = df.copy()
    df["Cluster"] = labels + 1   # 1-based numbering for display

    summary = (
        df.groupby("Cluster")
        .agg(
            Count          = ("CustomerID",              "count"),
            Avg_Age        = ("Age",                    "mean"),
            Avg_Income_k   = ("Annual Income (k$)",     "mean"),
            Avg_Spend_Score= ("Spending Score (1-100)", "mean"),
            Female_Pct     = ("Gender",                 lambda x: (x == "Female").mean() * 100),
        )
        .round(1)
    )

    # ── Assign descriptive labels ──────────────────────────────────────────────
    segment_labels = []
    for _, row in summary.iterrows():
        if row["Avg_Spend_Score"] >= 65 and row["Avg_Income_k"] >= 70:
            label = "💎 High-Value Spenders"
        elif row["Avg_Spend_Score"] >= 65 and row["Avg_Income_k"] < 70:
            label = "🛍️  Impulsive Shoppers"
        elif row["Avg_Spend_Score"] < 40 and row["Avg_Income_k"] >= 70:
            label = "💰 Careful High Earners"
        elif row["Avg_Spend_Score"] < 40 and row["Avg_Income_k"] < 70:
            label = "📉 Low-Activity Customers"
        else:
            label = "📊 Moderate Spenders"
        segment_labels.append(label)

    summary["Segment"] = segment_labels

    print("\n" + "═" * 75)
    print("  CUSTOMER SEGMENTATION — CLUSTER SUMMARY")
    print("═" * 75)
    print(summary.rename(columns={
        "Count":           "Customers",
        "Avg_Age":         "Avg Age",
        "Avg_Income_k":    "Avg Income (k$)",
        "Avg_Spend_Score": "Avg Spend Score",
        "Female_Pct":      "Female %",
    }).to_string())
    print("═" * 75 + "\n")


def main():
    print("=" * 60)
    print("  Customer Segmentation using K-Means Clustering")
    print("  CST 362 — Programming in Python")
    print("=" * 60 + "\n")

    # 1. Dataset
    ensure_dataset()

    # 2. Preprocess
    df, X_scaled, scaler = load_and_preprocess(DATA_PATH)

    # 3. Cluster
    labels, optimal_k, wcss, km, sil_score = run_clustering(X_scaled)

    # Attach labels to df for visualisations that need original values
    df["Cluster_Label"] = labels

    # 4. Visualise
    saved_paths = generate_all_plots(df, labels, wcss, optimal_k, OUTPUT_DIR)

    # 5. Summary
    print_cluster_summary(df, labels)

    print("[Main] ✅ Pipeline complete!")
    print(f"       Clusters formed  : {optimal_k}")
    print(f"       Silhouette Score : {sil_score:.4f}  (closer to 1.0 = better)")
    print(f"       Output directory : {OUTPUT_DIR}")
    print(f"       Plots saved      : {len(saved_paths)}\n")


if __name__ == "__main__":
    main()
