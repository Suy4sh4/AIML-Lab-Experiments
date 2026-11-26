# Program to implement K-Means Clustering on Auto MPG dataset
# AIML Practical 11

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

path = Path(__file__).resolve().parent / 'data' / 'auto-mpg.csv'
df = pd.read_csv(path, na_values='?')

features = ['cylinders', 'displacement', 'horsepower',
            'weight', 'acceleration', 'model_year']
X = df[features]

# try different values of k and pick the best silhouette score
best_k, best_score = 0, -1
for k in range(2, 7):
    pipe = make_pipeline(
        SimpleImputer(strategy='median'),
        StandardScaler(),
        KMeans(n_clusters=k, n_init=10, random_state=42)
    )
    labels = pipe.fit_predict(X)
    score = silhouette_score(pipe[:-1].transform(X), labels)
    print("k =", k, "| silhouette =", round(score, 4),
          "| inertia =", round(pipe[-1].inertia_, 2))
    if score > best_score:
        best_k, best_score = k, score

print("\nBest k:", best_k)

pipe = make_pipeline(
    SimpleImputer(strategy='median'),
    StandardScaler(),
    KMeans(n_clusters=best_k, n_init=10, random_state=42)
)
df['cluster'] = pipe.fit_predict(X)

print("\nCluster summary:")
print(df.groupby('cluster').agg(
    cars=('mpg', 'size'),
    avg_mpg=('mpg', 'mean'),
    avg_weight=('weight', 'mean')
).round(2).to_string())

output = Path(__file__).resolve().parent / 'output'
output.mkdir(exist_ok=True)
plt.figure(figsize=(6, 4))
for cluster in range(best_k):
    part = df[df['cluster'] == cluster]
    plt.scatter(part['weight'], part['mpg'], s=18, label='cluster ' + str(cluster))
plt.xlabel('Weight')
plt.ylabel('MPG')
plt.title('K-Means Clustering')
plt.legend()
plt.tight_layout()
plt.savefig(output / 'kmeans.png', dpi=120)
plt.close()
print("Plot saved in the output folder.")
