"""
AIML Lab - Experiment 11: K-Means Clustering

Aim
    Cluster a multidimensional dataset from UCI (Auto MPG) with K-Means and
    judge the result using the silhouette score and a cluster visualisation.

Theory
    K-Means assigns each point to the nearest of k centroids, then moves each
    centroid to the mean of its points. The two steps repeat until assignments
    stop changing. Because it uses distances, features must be standardised
    first; horsepower in the hundreds would otherwise swamp model year.

    Silhouette score lies between -1 and 1. Values near 1 mean the clusters
    are tight and well separated. We try k = 2..6 and keep the best score.

Run
    python 11_kmeans.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA = Path(__file__).resolve().parent / "data" / "auto-mpg.csv"
OUTPUT = Path(__file__).resolve().parent / "output"
FEATURES = ["cylinders", "displacement", "horsepower",
            "weight", "acceleration", "model_year"]


def main():
    df = pd.read_csv(DATA, na_values="?")
    X = df[FEATURES]

    scores = []
    for k in range(2, 7):
        model = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            KMeans(n_clusters=k, n_init=10, random_state=42),
        )
        labels = model.fit_predict(X)
        score = silhouette_score(model[:-1].transform(X), labels)
        scores.append((k, score))
        print(f"k = {k}  silhouette = {score:.4f}  "
              f"inertia = {model[-1].inertia_:.2f}")

    best_k, best_score = max(scores, key=lambda pair: pair[1])
    print("\nBest k:", best_k, "with silhouette", round(best_score, 4))

    model = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        KMeans(n_clusters=best_k, n_init=10, random_state=42),
    )
    labels = model.fit_predict(X)
    df["cluster"] = labels

    print("\nCluster sizes and average MPG")
    print(df.groupby("cluster").agg(
        cars=("mpg", "size"),
        avg_mpg=("mpg", "mean"),
        avg_weight=("weight", "mean"),
    ).round(2).to_string())

    OUTPUT.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 4))
    for cluster in range(best_k):
        part = df[df["cluster"] == cluster]
        ax.scatter(part["weight"], part["mpg"], s=18, label=f"cluster {cluster}")
    ax.set_xlabel("Weight (lb)")
    ax.set_ylabel("MPG")
    ax.set_title(f"K-Means on Auto MPG (k = {best_k})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT / "kmeans_clusters.png", dpi=120)
    plt.close(fig)
    print("\nPlot saved to:", OUTPUT / "kmeans_clusters.png")


if __name__ == "__main__":
    main()
