"""
AIML Lab - Experiment 12: Hierarchical Clustering vs K-Means

Aim
    Apply hierarchical (agglomerative) clustering to the Iris dataset, draw a
    dendrogram and compare its clusters with K-Means.

Theory
    Hierarchical clustering starts with every point in its own cluster and
    repeatedly merges the two closest clusters. Ward linkage merges the pair
    that increases the within-cluster variance the least. The history of
    merges is shown as a dendrogram; cutting it at the right height gives the
    final clusters.

    Adjusted Rand Index (ARI) compares two clusterings while ignoring label
    names: 1 means they agree completely, 0 is what random labelling gives.

Run
    python 12_hierarchical.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.datasets import load_iris
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler

OUTPUT = Path(__file__).resolve().parent / "output"


def main():
    iris = load_iris()
    X = StandardScaler().fit_transform(iris.data)

    linked = linkage(X, method="ward")

    OUTPUT.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 5))
    dendrogram(
        linked,
        labels=iris.target_names[iris.target],
        leaf_rotation=90,
        ax=ax,
        color_threshold=8,
    )
    ax.set_title("Hierarchical clustering - Iris (Ward linkage)")
    ax.set_xlabel("Samples")
    ax.set_ylabel("Distance")
    fig.tight_layout()
    fig.savefig(OUTPUT / "dendrogram_iris.png", dpi=120)
    plt.close(fig)
    print("Dendrogram saved to:", OUTPUT / "dendrogram_iris.png")

    hierarchical = AgglomerativeClustering(n_clusters=3, linkage="ward").fit_predict(X)
    kmeans = KMeans(n_clusters=3, n_init=10, random_state=42).fit_predict(X)

    print("\nCluster sizes")
    print("  hierarchical:", np.bincount(hierarchical).tolist())
    print("  k-means     :", np.bincount(kmeans).tolist())

    print("\nAgreement between the two methods")
    print("  Adjusted Rand Index:", round(adjusted_rand_score(hierarchical, kmeans), 4))
    print("  ARI vs true species (hierarchical):",
          round(adjusted_rand_score(iris.target, hierarchical), 4))
    print("  ARI vs true species (k-means)     :",
          round(adjusted_rand_score(iris.target, kmeans), 4))

    print("\nHow the cluster labels line up (rows = hierarchical, columns = k-means)")
    print(pd.crosstab(hierarchical, kmeans).to_string())


if __name__ == "__main__":
    main()
