import os
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

IN_PATH = r"E:\clustering\results\features_clean.csv"
OUT_DIR = r"E:\clustering\results"
os.makedirs(OUT_DIR, exist_ok=True)

K_MAIN = 5
RANDOM_STATE = 42


def load_features():
  df = pd.read_csv(IN_PATH)
  feature_cols = df.select_dtypes(include=[np.number]).columns.tolist()
  return df, feature_cols


def run_elbow(X, k_min=2, k_max=10):
  rows = []
  for k in range(k_min, k_max + 1):
    model = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
    labels = model.fit_predict(X)
    sil = silhouette_score(
        X, labels, sample_size=min(3000, len(X)), random_state=RANDOM_STATE
    )
    rows.append([k, model.inertia_, sil])
    print(
        f"k = {k} | inertia = {round(model.inertia_, 2)} | silhouette ="
        f" {round(sil, 4)}"
    )
  return pd.DataFrame(rows, columns=["k", "inertia", "silhouette"])


if __name__ == "__main__":
  df, feature_cols = load_features()
  print("Use", len(feature_cols), "features:", feature_cols)

  # 3.1 Standardize features
  scaler = StandardScaler()
  X = scaler.fit_transform(df[feature_cols])

  # 3.2 Elbow + silhouette
  print("\n--- Elbow method ---")
  elbow = run_elbow(X, k_min=2, k_max=10)
  elbow.to_csv(os.path.join(OUT_DIR, "elbow_result.csv"), index=False)

  # 3.3 Train K-Means with k = K_MAIN and k = 2
  print(f"\n--- Train K-Means k = {K_MAIN} ---")
  km_main = KMeans(n_clusters=K_MAIN, n_init=10, random_state=RANDOM_STATE)
  cluster_main = km_main.fit_predict(X)

  print("--- Train K-Means k = 2 ---")
  km2 = KMeans(n_clusters=2, n_init=10, random_state=RANDOM_STATE)
  cluster_k2 = km2.fit_predict(X)

  # 3.4 Reduce to 2D with PCA (for plotting)
  pca = PCA(n_components=2, random_state=RANDOM_STATE)
  X_pca = pca.fit_transform(X)
  print("PCA explained variance:", pca.explained_variance_ratio_.round(3))

  # Save cluster result
  result = df.copy()
  result[f"cluster_k{K_MAIN}"] = cluster_main
  result["cluster_k2"] = cluster_k2
  result["pc1"] = X_pca[:, 0]
  result["pc2"] = X_pca[:, 1]
  result.to_csv(os.path.join(OUT_DIR, "cluster_result.csv"), index=False)

  # Save cluster centers (back to original scale)
  centers = scaler.inverse_transform(km_main.cluster_centers_)
  centers_df = pd.DataFrame(centers, columns=feature_cols)
  centers_df.insert(0, "cluster", range(K_MAIN))
  centers_df.to_csv(os.path.join(OUT_DIR, "cluster_centers.csv"), index=False)

  print(f"\nCluster size (k={K_MAIN}):")
  print(result[f"cluster_k{K_MAIN}"].value_counts().sort_index())
  print(
      "\nSaved -> results/elbow_result.csv, results/cluster_result.csv,"
      " results/cluster_centers.csv"
  )
