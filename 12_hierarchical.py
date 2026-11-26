# Program to implement Hierarchical Clustering on Iris dataset
# AIML Practical 12

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.datasets import load_iris
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler

iris = load_iris()
X = StandardScaler().fit_transform(iris.data)

linked = linkage(X, method='ward')

output = Path(__file__).resolve().parent / 'output'
output.mkdir(exist_ok=True)
plt.figure(figsize=(9, 5))
dendrogram(linked, labels=iris.target_names[iris.target],
           leaf_rotation=90, color_threshold=8)
plt.title('Dendrogram - Hierarchical Clustering')
plt.xlabel('Samples')
plt.ylabel('Distance')
plt.tight_layout()
plt.savefig(output / 'dendrogram.png', dpi=120)
plt.close()
print("Dendrogram saved in the output folder.")

hier = AgglomerativeClustering(n_clusters=3, linkage='ward').fit_predict(X)
kmeans = KMeans(n_clusters=3, n_init=10, random_state=42).fit_predict(X)

print("\nCluster sizes (hierarchical):", np.bincount(hier).tolist())
print("Cluster sizes (k-means):", np.bincount(kmeans).tolist())
print("Similarity between the two methods:",
      round(adjusted_rand_score(hier, kmeans), 4))
print("Similarity with actual species (hierarchical):",
      round(adjusted_rand_score(iris.target, hier), 4))
print("Similarity with actual species (k-means):",
      round(adjusted_rand_score(iris.target, kmeans), 4))
