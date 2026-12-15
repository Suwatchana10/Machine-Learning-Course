#ML-02-Data Preprocessing 
# ML-02-Clustering

EEG Clustering is a Python project that uses K-Means to group 32-channel EEG feature data. It includes data cleaning, feature scaling, K-Means clustering, internal evaluation, parameter tuning, and visualization saved as `.csv` and `.png` files.

## Dataset and Experiment Setup

| Setting | Value |
| :--- | :--- |
| Dataset | `features_raw.csv` (unlabeled EEG features) |
| Samples | `8,064` rows |
| Features | `32` numeric EEG channels (`Fp1` to `O2`, after removing `Unnamed: 32`) |
| Scaling | `StandardScaler` (mean ~ 0, std ~ 1) |
| Algorithm | `K-Means`, `n_init=10`, `random_state=42` |
| Models | `k = 5` (main) and `k = 2` |
| Choosing k | Elbow method (`inertia`) + `silhouette_score`, `k = 2–10` |
| Visualization | PCA to 2D (`PC1` 59.00% + `PC2` 22.78% = `81.78%` variance explained) |

## Project Structure

```text
clustering/
├── step1_load_data.py        # Inspect raw CSV shape, columns, and sample rows
├── step1_load_clean.py       # Remove Unnamed columns -> results/features_clean.csv
├── step2_prepare_features.py # Handle inf/NaN and scale features -> results/features_scaled.csv
├── step3_k_mean.py           # Elbow + K-Means (k=2, k=5) + PCA -> results/cluster_result.csv
├── step4_evaluation.py       # Internal metrics & cluster summary -> results/evaluation.csv
├── step5_tune_kmean.py       # Grid search & seed stability -> results/tuning_*.csv
├── step6_plot_mydata.py      # Plot tuning & stability charts -> figures/*.png
├── results/                  # Output .csv files
└── figures/                  # Output .png / image files
```

## How to Run

Install the required packages first (update `FILE_PATH` / `file_path` in Step 1 scripts if your CSV is stored in a different path):

```bash
pip install numpy pandas scikit-learn matplotlib
```

Run the pipeline in order:

```bash
python step1_load_data.py
python step1_load_clean.py
python step2_prepare_features.py
python step3_k_mean.py
python step4_evaluation.py
python step5_tune_kmean.py
python step6_plot_mydata.py
```

## Clustering Performance

| Model | Cluster Sizes | Silhouette | Davies-Bouldin | Calinski-Harabasz |
| :--- | :--- | :---: | :---: | :---: |
| K-Means, `k = 5` | Cluster 0: 3,446 · Cluster 1: 3,668 · Cluster 2: 61 · Cluster 3: 257 · Cluster 4: 632 | `0.1730` | `1.1977` | `2267.02` |
| K-Means, `k = 2` | Cluster 0: 7,673 · Cluster 1: 391 | `0.5628` | `0.9027` | `1970.40` |

**Summary:** With `k = 2`, Silhouette (`0.5628`) and Davies-Bouldin (`0.9027`) are better separated than `k = 5` (`0.1730` and `1.1977`), while most samples (`7,673` out of `8,064`) group into Cluster 0 and `391` samples form a smaller group.

![K-Means Clusters k=2 vs k=5](figures/pca_kmeans_k2_vs_k5.webp)

| **PCA: K-Means (`k = 2`) vs K-Means (`k = 5`)**<br>Data clusters densely near the center with long tails along the axes; 2D PCA captures 81.78% of total variance. |
| :--- |

## Fine-Tuning K-Means Parameters

| Parameter | Values tested | Effect on result |
| :--- | :--- | :--- |
| `scaler` | `standard`, `minmax`, `robust` | Changes scale sensitivity and silhouette/inertia values across `k` |
| `n_clusters` | `2, 3, 4, 5, 6` | Higher `k` lowers inertia and splits smaller tail groups |
| `n_init` | `1, 10, 20` | Higher `n_init` reduces variance across random seeds |
| `init` | `k-means++`, `random` | `k-means++` is generally more consistent across seeds |
| `max_iter` | `10, 100, 300` | Controls iteration cap before stopping |
| `algorithm` | `lloyd`, `elkan` | Computes K-Means assignments with different distance bounds |

### Best Grid Search Setting per Scaler and `k` (by Silhouette)

| Scaler | `k` | `init` | `n_init` | `max_iter` | `algorithm` | Inertia | `n_iter` | Time (s) | Silhouette |
| :--- | :---: | :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: |
| `minmax` | 2 | `k-means++` | 10 | 300 | `lloyd` | 1097.05 | 8 | 0.1374 | 0.5266 |
| `minmax` | 3 | `random` | 20 | 10 | `lloyd` | 894.94 | 10 | 0.0929 | 0.5151 |
| `minmax` | 4 | `random` | 1 | 10 | `lloyd` | 851.74 | 10 | 0.0092 | 0.2093 |
| `minmax` | 5 | `k-means++` | 1 | 10 | `lloyd` | 695.71 | 10 | 0.0116 | 0.1726 |
| `minmax` | 6 | `random` | 1 | 10 | `lloyd` | 633.87 | 10 | 0.0096 | 0.1720 |
| `robust` | 2 | `k-means++` | 1 | 300 | `lloyd` | 288261.68 | 49 | 0.0551 | 0.6242 |
| `robust` | 3 | `random` | 20 | 10 | `lloyd` | 206503.10 | 10 | 0.1065 | 0.6204 |
| `robust` | 4 | `random` | 20 | 10 | `lloyd` | 173280.28 | 10 | 0.0766 | 0.2250 |
| `robust` | 5 | `k-means++` | 20 | 10 | `lloyd` | 148856.39 | 10 | 0.1366 | 0.2064 |
| `robust` | 6 | `k-means++` | 1 | 10 | `lloyd` | 132384.04 | 10 | 0.0151 | 0.2074 |
| `standard` | 2 | `k-means++` | 20 | 300 | `lloyd` | 207366.38 | 51 | 0.1896 | 0.5628 |
| `standard` | 3 | `random` | 20 | 10 | `lloyd` | 161332.69 | 10 | 0.0585 | 0.5656 |
| `standard` | 4 | `k-means++` | 1 | 10 | `lloyd` | 153582.82 | 10 | 0.0118 | 0.3304 |
| `standard` | 5 | `random` | 1 | 10 | `lloyd` | 125572.77 | 10 | 0.0140 | 0.1879 |
| `standard` | 6 | `random` | 1 | 300 | `lloyd` | 110790.85 | 44 | 0.0229 | 0.1734 |

### Stability over 10 Random Seeds (`standard` scaler, `k = 5`)

| `init` | `n_init` | Inertia (mean ± std) | Silhouette (mean ± std) |
| :--- | :---: | :---: | :---: |
| `k-means++` | 1 | `122051.526 ± 230.9078` | `0.1622 ± 0.0049` |
| `k-means++` | 10 | `121427.255 ± 0.9100` | `0.1736 ± 0.0002` |
| `k-means++` | 20 | `121426.499 ± 0.5469` | `0.1735 ± 0.0001` |
| `random` | 1 | `122121.422 ± 70.2252` | `0.1604 ± 0.0027` |
| `random` | 10 | `121899.085 ± 248.9039` | `0.1664 ± 0.0038` |
| `random` | 20 | `121721.915 ± 310.1240` | `0.1691 ± 0.0046` |

**Conclusion:** Using `k-means++` with `n_init = 10` or `20` produces very low variance across random seeds (`inertia std` under `1.0`), whereas `random` initialization fluctuates much more.

![Grid Search Scaler and k](figures/9_tuning_scaler_k.png)

| **Scaler and k**<br>Compares Silhouette, Inertia, and execution time across `standard`, `minmax`, and `robust` scalers for `k = 2` to `6`. |
| :--- |

![Stability over 10 Seeds](figures/11_tuning_stability.png)

| **Stability (10 Seeds)**<br>Shows mean and standard deviation of Inertia and Silhouette across `init` and `n_init` (`standard` scaler, `k = 5`). |
| :--- |

## Generated Output Files

* `results/features_clean.csv` — cleaned dataset without `Unnamed` columns
* `results/features_scaled.csv` — `StandardScaler`-transformed features
* `results/elbow_result.csv` — inertia and silhouette scores for `k = 2–10`
* `results/cluster_result.csv` — cluster assignments (`k = 5`, `k = 2`) and 2D PCA coordinates (`pc1`, `pc2`)
* `results/cluster_centers.csv` — cluster centers inverse-transformed to the original feature scale (`k = 5`)
* `results/evaluation.csv`, `results/cluster_summary_k5.csv`, `results/cluster_summary_k2.csv` — internal metrics and cluster size summaries
* `results/tuning_result.csv`, `results/tuning_best_per_k.csv`, `results/tuning_stability.csv`, `results/cluster_result_tuned.csv` — tuning grid search, seed stability, and tuned clustering outputs
* `figures/9_tuning_scaler_k.png`, `figures/11_tuning_stability.png` — plots generated by `step6_plot_mydata.py`
````[cite: 1, 3, 4, 5, 6, 7]
