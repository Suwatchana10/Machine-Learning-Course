import os
import time
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

CLEAN_PATH = r"E:\clustering\results\features_clean.csv"
RESULT_PATH = r"E:\clustering\results\cluster_result.csv"
OUT_DIR = r"E:\clustering\results"
os.makedirs(OUT_DIR, exist_ok=True)

RANDOM_STATE = 42

K_LIST = [2, 3, 4, 5, 6]
INIT_LIST = ["k-means++", "random"]
N_INIT_LIST = [1, 10, 20]
MAX_ITER_LIST = [10, 100, 300]
ALGORITHM_LIST = ["lloyd", "elkan"]
SCALER_LIST = ["standard", "minmax", "robust"]


def get_scaler(name):
  if name == "standard":
    return StandardScaler()
  if name == "minmax":
    return MinMaxScaler()
  return RobustScaler()


def run_one(X, k, init, n_init, max_iter, algorithm, seed):
  start = time.time()
  model = KMeans(
      n_clusters=k,
      init=init,
      n_init=n_init,
      max_iter=max_iter,
      algorithm=algorithm,
      random_state=seed,
  )
  cluster = model.fit_predict(X)
  used_time = round(time.time() - start, 4)
  sil = silhouette_score(
      X, cluster, sample_size=min(3000, len(X)), random_state=RANDOM_STATE
  )
  return {
      "inertia": round(float(model.inertia_), 2),
      "n_iter": int(model.n_iter_),
      "time_sec": used_time,
      "silhouette": round(float(sil), 4),
  }, cluster


if __name__ == "__main__":
  df = pd.read_csv(CLEAN_PATH)
  feature_cols = df.select_dtypes(include=[np.number]).columns.tolist()

  X_scaled = {}
  for s in SCALER_LIST:
    X_scaled[s] = get_scaler(s).fit_transform(df[feature_cols])

  # --- Experiment 1: Grid search ---
  print("=== Experiment 1: Grid search ===")
  rows = []
  total = (
      len(SCALER_LIST)
      * len(K_LIST)
      * len(INIT_LIST)
      * len(N_INIT_LIST)
      * len(MAX_ITER_LIST)
      * len(ALGORITHM_LIST)
  )
  count = 0

  for scaler in SCALER_LIST:
    for k in K_LIST:
      for init in INIT_LIST:
        for n_init in N_INIT_LIST:
          for max_iter in MAX_ITER_LIST:
            for algorithm in ALGORITHM_LIST:
              score, _ = run_one(
                  X_scaled[scaler],
                  k,
                  init,
                  n_init,
                  max_iter,
                  algorithm,
                  RANDOM_STATE,
              )
              row = {
                  "scaler": scaler,
                  "k": k,
                  "init": init,
                  "n_init": n_init,
                  "max_iter": max_iter,
                  "algorithm": algorithm,
              }
              row.update(score)
              rows.append(row)
              count += 1
    print("scaler", scaler, "done (", count, "/", total, ")")

  tuning = pd.DataFrame(rows)
  tuning.to_csv(os.path.join(OUT_DIR, "tuning_result.csv"), index=False)

  sorted_tuning = tuning.sort_values(
      ["silhouette", "n_init", "max_iter"], ascending=False
  )
  best_per_k = sorted_tuning.drop_duplicates(["scaler", "k"]).sort_values(
      ["scaler", "k"]
  )
  best_per_k.to_csv(os.path.join(OUT_DIR, "tuning_best_per_k.csv"), index=False)

  print("\nBest setting for each scaler and k (by silhouette):")
  print(best_per_k.to_string(index=False))

  # --- Experiment 2: Stability with 10 seeds (standard, k=5) ---
  print("\n=== Experiment 2: Stability (10 seeds, standard scaler, k=5) ===")
  stab_rows = []
  for init in INIT_LIST:
    for n_init in N_INIT_LIST:
      for seed in range(10):
        score, _ = run_one(
            X_scaled["standard"], 5, init, n_init, 300, "lloyd", seed
        )
        row = {"init": init, "n_init": n_init, "seed": seed}
        row.update(score)
        stab_rows.append(row)

  stability = pd.DataFrame(stab_rows)
  stability.to_csv(os.path.join(OUT_DIR, "tuning_stability.csv"), index=False)

  summary = (
      stability.groupby(["init", "n_init"])
      .agg(
          inertia_mean=("inertia", "mean"),
          inertia_std=("inertia", "std"),
          silhouette_mean=("silhouette", "mean"),
          silhouette_std=("silhouette", "std"),
      )
      .round(4)
  )
  print(summary)

  # --- Train tuned model (standard, k=5) ---
  tuned = best_per_k[
      (best_per_k["scaler"] == "standard") & (best_per_k["k"] == 5)
  ].iloc[0]
  print(
      "\nTuned model (standard, k=5): init =",
      tuned["init"],
      ", n_init =",
      int(tuned["n_init"]),
      ", max_iter =",
      int(tuned["max_iter"]),
      ", algorithm =",
      tuned["algorithm"],
  )

  _, cluster_tuned = run_one(
      X_scaled["standard"],
      5,
      tuned["init"],
      int(tuned["n_init"]),
      int(tuned["max_iter"]),
      tuned["algorithm"],
      RANDOM_STATE,
  )

  base = pd.read_csv(RESULT_PATH)
  result_tuned = pd.DataFrame()
  if "pc1" in base.columns and "pc2" in base.columns:
    result_tuned["pc1"] = base["pc1"]
    result_tuned["pc2"] = base["pc2"]
  result_tuned["cluster_tuned"] = cluster_tuned
  result_tuned.to_csv(
      os.path.join(OUT_DIR, "cluster_result_tuned.csv"), index=False
  )

  print(
      "\nSaved -> results/tuning_result.csv, results/tuning_best_per_k.csv,"
      " results/tuning_stability.csv, results/cluster_result_tuned.csv"
  )