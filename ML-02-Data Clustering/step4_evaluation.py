import os
import numpy as np
import pandas as pd
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler

CLEAN_PATH = r"E:\clustering\results\features_clean.csv"
RESULT_PATH = r"E:\clustering\results\cluster_result.csv"
OUT_DIR = r"E:\clustering\results"
os.makedirs(OUT_DIR, exist_ok=True)


def evaluate_internal(X, cluster, name):
  sil = silhouette_score(
      X, cluster, sample_size=min(3000, len(X)), random_state=42
  )
  db = davies_bouldin_score(X, cluster)
  ch = calinski_harabasz_score(X, cluster)
  return {
      "model": name,
      "n_clusters": int(len(set(cluster))),
      "silhouette": round(float(sil), 4),
      "davies_bouldin": round(float(db), 4),
      "calinski_harabasz": round(float(ch), 4),
  }


if __name__ == "__main__":
  features = pd.read_csv(CLEAN_PATH)
  result = pd.read_csv(RESULT_PATH)

  feature_cols = features.select_dtypes(include=[np.number]).columns.tolist()
  X = StandardScaler().fit_transform(features[feature_cols])

  scores = []
  if "cluster_k5" in result.columns:
    scores.append(evaluate_internal(X, result["cluster_k5"], "KMeans k=5"))
  if "cluster_k2" in result.columns:
    scores.append(evaluate_internal(X, result["cluster_k2"], "KMeans k=2"))

  scores_df = pd.DataFrame(scores)
  scores_df.to_csv(os.path.join(OUT_DIR, "evaluation.csv"), index=False)

  print("=== Internal Evaluation ===")
  print(scores_df.to_string(index=False))

  # สรุปขนาดแต่ละคลัสเตอร์ (แทน crosstab เพราะข้อมูลไม่มีคอลัมน์ label)
  if "cluster_k5" in result.columns:
    sum_k5 = result["cluster_k5"].value_counts().sort_index().reset_index()
    sum_k5.columns = ["cluster_k5", "count"]
    sum_k5["pct"] = (sum_k5["count"] / len(result) * 100).round(2)
    sum_k5.to_csv(os.path.join(OUT_DIR, "cluster_summary_k5.csv"), index=False)
    print("\n=== Cluster Summary (k=5) ===")
    print(sum_k5.to_string(index=False))

  if "cluster_k2" in result.columns:
    sum_k2 = result["cluster_k2"].value_counts().sort_index().reset_index()
    sum_k2.columns = ["cluster_k2", "count"]
    sum_k2["pct"] = (sum_k2["count"] / len(result) * 100).round(2)
    sum_k2.to_csv(os.path.join(OUT_DIR, "cluster_summary_k2.csv"), index=False)
    print("\n=== Cluster Summary (k=2) ===")
    print(sum_k2.to_string(index=False))

  print(
      "\nSaved -> results/evaluation.csv, results/cluster_summary_k5.csv,"
      " results/cluster_summary_k2.csv"
  )