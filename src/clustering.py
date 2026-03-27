"""
clustering.py
-------------
Implements the Elbow Method to determine the optimal number of clusters
and fits a KMeans model on the standardised customer data.
"""

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


def compute_wcss(X_scaled: np.ndarray, max_k: int = 10) -> list:
    """
    Compute Within-Cluster Sum of Squares (WCSS) for k = 1 … max_k.

    Parameters
    ----------
    X_scaled : np.ndarray  — standardised feature matrix
    max_k    : int         — maximum number of clusters to test

    Returns
    -------
    wcss : list of float
    """
    wcss = []
    for k in range(1, max_k + 1):
        km = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=42)
        km.fit(X_scaled)
        wcss.append(km.inertia_)
    return wcss


def find_optimal_k(wcss: list) -> int:
    """
    Use the 'elbow' heuristic (largest second-derivative drop) to pick k.

    Parameters
    ----------
    wcss : list of float

    Returns
    -------
    optimal_k : int  (minimum 2)
    """
    # Second difference of WCSS curve
    diffs = np.diff(wcss)
    second_diffs = np.diff(diffs)
    # +2 offset: one for diff shrinking the list, one for 1-based k
    optimal_k = int(np.argmax(np.abs(second_diffs)) + 2)
    return max(2, optimal_k)


def fit_kmeans(X_scaled: np.ndarray, k: int):
    """
    Fit KMeans with k clusters on scaled data.

    Parameters
    ----------
    X_scaled : np.ndarray
    k        : int — number of clusters

    Returns
    -------
    km     : fitted KMeans object
    labels : np.ndarray of shape (n_samples,)
    score  : float — silhouette score
    """
    km = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=42)
    labels = km.fit_predict(X_scaled)
    score = silhouette_score(X_scaled, labels)
    return km, labels, score


def run_clustering(X_scaled: np.ndarray, max_k: int = 10):
    """
    Full clustering pipeline: compute WCSS → pick k → fit KMeans.

    Returns
    -------
    labels    : np.ndarray
    optimal_k : int
    wcss      : list[float]
    km        : fitted KMeans
    sil_score : float
    """
    print("[Clustering] Computing WCSS for Elbow Method …")
    wcss = compute_wcss(X_scaled, max_k=max_k)

    optimal_k = find_optimal_k(wcss)
    print(f"[Clustering] Optimal K selected : {optimal_k}")

    km, labels, sil_score = fit_kmeans(X_scaled, k=optimal_k)
    print(f"[Clustering] Silhouette Score   : {sil_score:.4f}")
    print(f"[Clustering] Inertia (WCSS)     : {km.inertia_:.2f}\n")

    return labels, optimal_k, wcss, km, sil_score
