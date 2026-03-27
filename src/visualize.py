"""
visualize.py
------------
Produces four publication-quality plots and saves them in outputs/.

Plots
-----
1. Elbow Curve           — WCSS vs k
2. Income vs Spending    — 2D scatter coloured by cluster label
3. Age vs Spending       — 2D scatter coloured by cluster label
4. Pairplot              — all 4 features coloured by cluster label
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # non-interactive backend (safe for all envs)
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import seaborn as sns

# ── Colour palette ─────────────────────────────────────────────────────────────
PALETTE = [
    "#E63946", "#457B9D", "#2A9D8F", "#F4A261",
    "#E9C46A", "#9B5DE5", "#F15BB5", "#00BBF9",
    "#06D6A0", "#FB8500"
]


def _out(filename: str, output_dir: str) -> str:
    os.makedirs(output_dir, exist_ok=True)
    return os.path.join(output_dir, filename)


# ── Plot 1: Elbow Curve ────────────────────────────────────────────────────────
def plot_elbow(wcss: list, optimal_k: int, output_dir: str) -> str:
    k_range = range(1, len(wcss) + 1)
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(k_range, wcss, "o-", color="#457B9D", linewidth=2.5, markersize=7,
            label="WCSS")
    ax.axvline(x=optimal_k, color="#E63946", linestyle="--", linewidth=1.8,
               label=f"Optimal K = {optimal_k}")

    ax.set_title("Elbow Method — Optimal Number of Clusters", fontsize=14,
                 fontweight="bold")
    ax.set_xlabel("Number of Clusters (k)", fontsize=12)
    ax.set_ylabel("WCSS (Within-Cluster Sum of Squares)", fontsize=12)
    ax.legend(fontsize=11)
    ax.grid(True, linestyle="--", alpha=0.5)
    fig.tight_layout()

    path = _out("elbow_curve.png", output_dir)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[Visualize] Saved → {path}")
    return path


# ── Plot 2: Annual Income vs Spending Score ────────────────────────────────────
def plot_income_vs_spending(df: pd.DataFrame, labels: np.ndarray,
                            output_dir: str) -> str:
    n_clusters = len(set(labels))
    colors = [PALETTE[i % len(PALETTE)] for i in range(n_clusters)]

    fig, ax = plt.subplots(figsize=(9, 6))

    for cluster_id in sorted(set(labels)):
        mask = labels == cluster_id
        ax.scatter(
            df.loc[mask, "Annual Income (k$)"],
            df.loc[mask, "Spending Score (1-100)"],
            color=colors[cluster_id],
            s=70, edgecolors="white", linewidths=0.5, alpha=0.85,
            label=f"Cluster {cluster_id + 1}"
        )

    ax.set_title("Customer Clusters — Annual Income vs Spending Score",
                 fontsize=14, fontweight="bold")
    ax.set_xlabel("Annual Income (k$)", fontsize=12)
    ax.set_ylabel("Spending Score (1–100)", fontsize=12)
    ax.legend(title="Cluster", fontsize=10, title_fontsize=11)
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()

    path = _out("clusters_income_spending.png", output_dir)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[Visualize] Saved → {path}")
    return path


# ── Plot 3: Age vs Spending Score ──────────────────────────────────────────────
def plot_age_vs_spending(df: pd.DataFrame, labels: np.ndarray,
                         output_dir: str) -> str:
    n_clusters = len(set(labels))
    colors = [PALETTE[i % len(PALETTE)] for i in range(n_clusters)]

    fig, ax = plt.subplots(figsize=(9, 6))

    for cluster_id in sorted(set(labels)):
        mask = labels == cluster_id
        ax.scatter(
            df.loc[mask, "Age"],
            df.loc[mask, "Spending Score (1-100)"],
            color=colors[cluster_id],
            s=70, edgecolors="white", linewidths=0.5, alpha=0.85,
            label=f"Cluster {cluster_id + 1}"
        )

    ax.set_title("Customer Clusters — Age vs Spending Score",
                 fontsize=14, fontweight="bold")
    ax.set_xlabel("Age", fontsize=12)
    ax.set_ylabel("Spending Score (1–100)", fontsize=12)
    ax.legend(title="Cluster", fontsize=10, title_fontsize=11)
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()

    path = _out("clusters_age_spending.png", output_dir)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[Visualize] Saved → {path}")
    return path


# ── Plot 4: Pairplot (all 4 features) ─────────────────────────────────────────
def plot_pairplot(df: pd.DataFrame, labels: np.ndarray, output_dir: str) -> str:
    plot_df = df[["Age", "Annual Income (k$)", "Spending Score (1-100)",
                  "Gender_Encoded"]].copy()
    plot_df.rename(columns={"Gender_Encoded": "Gender\n(0=M,1=F)"}, inplace=True)
    plot_df["Cluster"] = [f"Cluster {l + 1}" for l in labels]

    n_clusters = len(set(labels))
    palette = {f"Cluster {i + 1}": PALETTE[i % len(PALETTE)]
               for i in range(n_clusters)}

    g = sns.pairplot(plot_df, hue="Cluster", palette=palette,
                     plot_kws={"alpha": 0.7, "s": 40, "edgecolor": "white",
                               "linewidth": 0.3},
                     diag_kind="kde")
    g.figure.suptitle("Pairplot of All Features by Customer Cluster",
                       y=1.02, fontsize=13, fontweight="bold")

    path = _out("pairplot.png", output_dir)
    g.figure.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(g.figure)
    print(f"[Visualize] Saved → {path}")
    return path


# ── Plot 5: Cluster Size Bar Chart ─────────────────────────────────────────────
def plot_cluster_sizes(labels: np.ndarray, output_dir: str) -> str:
    unique, counts = np.unique(labels, return_counts=True)
    cluster_names = [f"Cluster {i + 1}" for i in unique]
    colors = [PALETTE[i % len(PALETTE)] for i in unique]

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(cluster_names, counts, color=colors, edgecolor="white",
                  linewidth=1.2)

    for bar, count in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                str(count), ha="center", va="bottom", fontsize=11,
                fontweight="bold")

    ax.set_title("Number of Customers per Cluster", fontsize=14,
                 fontweight="bold")
    ax.set_xlabel("Cluster", fontsize=12)
    ax.set_ylabel("Customer Count", fontsize=12)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    fig.tight_layout()

    path = _out("cluster_sizes.png", output_dir)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[Visualize] Saved → {path}")
    return path


# ── Master call ────────────────────────────────────────────────────────────────
def generate_all_plots(df: pd.DataFrame, labels: np.ndarray,
                       wcss: list, optimal_k: int, output_dir: str) -> list:
    """Generate all 5 plots and return list of saved file paths."""
    print("[Visualize] Generating charts …")
    paths = [
        plot_elbow(wcss, optimal_k, output_dir),
        plot_income_vs_spending(df, labels, output_dir),
        plot_age_vs_spending(df, labels, output_dir),
        plot_pairplot(df, labels, output_dir),
        plot_cluster_sizes(labels, output_dir),
    ]
    print(f"[Visualize] All {len(paths)} charts saved.\n")
    return paths
