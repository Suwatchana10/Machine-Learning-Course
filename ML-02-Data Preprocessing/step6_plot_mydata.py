# Step 6: Plot tuning results using the values from my Step 5 output
# Input : values copied from the Step 5 console output
# Output: figures/9_tuning_scaler_k.png
#         figures/11_tuning_stability.png

import os
import pandas as pd
import matplotlib.pyplot as plt

FIG_DIR = "figures"

# --------------------------------------------------
# Experiment 1: Grid Search
# Best setting for each scaler and k (by silhouette)
# Values copied from the Step 5 console output
# --------------------------------------------------

grid_data = [
    # scaler, k, init, n_init, max_iter, algorithm, inertia, n_iter, time_sec, silhouette
    ("minmax", 2, "k-means++", 10, 300, "lloyd", 1097.05, 8, 0.1374, 0.5266),
    ("minmax", 3, "random",   20, 10,  "lloyd", 894.94, 10, 0.0929, 0.5151),
    ("minmax", 4, "random",    1, 10,  "lloyd", 851.74, 10, 0.0092, 0.2093),
    ("minmax", 5, "k-means++", 1, 10,  "lloyd", 695.71, 10, 0.0116, 0.1726),
    ("minmax", 6, "random",    1, 10,  "lloyd", 633.87, 10, 0.0096, 0.1720),

    ("robust", 2, "k-means++", 1, 300, "lloyd", 288261.68, 49, 0.0551, 0.6242),
    ("robust", 3, "random",   20, 10,  "lloyd", 206503.10, 10, 0.1065, 0.6204),
    ("robust", 4, "random",   20, 10,  "lloyd", 173280.28, 10, 0.0766, 0.2250),
    ("robust", 5, "k-means++",20, 10,  "lloyd", 148856.39, 10, 0.1366, 0.2064),
    ("robust", 6, "k-means++", 1, 10,  "lloyd", 132384.04, 10, 0.0151, 0.2074),

    ("standard", 2, "k-means++", 20, 300, "lloyd", 207366.38, 51, 0.1896, 0.5628),
    ("standard", 3, "random",    20, 10,  "lloyd", 161332.69, 10, 0.0585, 0.5656),
    ("standard", 4, "k-means++",  1, 10,  "lloyd", 153582.82, 10, 0.0118, 0.3304),
    ("standard", 5, "random",     1, 10,  "lloyd", 125572.77, 10, 0.0140, 0.1879),
    ("standard", 6, "random",     1, 300, "lloyd", 110790.85, 44, 0.0229, 0.1734),
]

grid = pd.DataFrame(
    grid_data,
    columns=[
        "scaler", "k", "init", "n_init", "max_iter",
        "algorithm", "inertia", "n_iter", "time_sec", "silhouette"
    ]
)


def plot_tuning_scaler_k():
    """Plot the available Grid Search measures for each scaler and k."""
    scalers = ["standard", "minmax", "robust"]
    colors = ["tab:blue", "tab:orange", "tab:green"]

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    measures = [
        ("silhouette", "Silhouette (higher is better)"),
        ("inertia", "Inertia (lower is better)"),
        ("time_sec", "Execution time (seconds)")
    ]

    for ax, (measure, title) in zip(axes, measures):
        for color, scaler in zip(colors, scalers):
            sub = grid[grid["scaler"] == scaler].sort_values("k")
            ax.plot(
                sub["k"], sub[measure],
                marker="o", linewidth=1.8,
                color=color, label=scaler
            )

        ax.set_title(title)
        ax.set_xlabel("Number of clusters (k)")
        ax.set_xticks([2, 3, 4, 5, 6])
        ax.grid(True, alpha=0.25)
        ax.legend()

    axes[0].set_ylabel("Score")
    axes[1].set_ylabel("Inertia")
    axes[2].set_ylabel("Seconds")

    plt.suptitle("Experiment 1: Grid Search - Effect of scaler and k")
    plt.tight_layout()
    plt.savefig(
        os.path.join(FIG_DIR, "9_tuning_scaler_k.png"),
        dpi=150, bbox_inches="tight"
    )
    plt.close()


# --------------------------------------------------
# Experiment 2: Stability (10 seeds, standard scaler, k=5)
# Values copied from the Step 5 console output
# --------------------------------------------------

stability_data = [
    # init, n_init, inertia_mean, inertia_std, silhouette_mean, silhouette_std
    ("k-means++", 1,  122051.526, 230.9078, 0.1622, 0.0049),
    ("k-means++", 10, 121427.255,   0.9100, 0.1736, 0.0002),
    ("k-means++", 20, 121426.499,   0.5469, 0.1735, 0.0001),
    ("random",     1, 122121.422,  70.2252, 0.1604, 0.0027),
    ("random",    10, 121899.085, 248.9039, 0.1664, 0.0038),
    ("random",    20, 121721.915, 310.1240, 0.1691, 0.0046),
]

stability = pd.DataFrame(
    stability_data,
    columns=[
        "init", "n_init", "inertia_mean", "inertia_std",
        "silhouette_mean", "silhouette_std"
    ]
)


def plot_tuning_stability():
    """Plot mean and standard deviation from the 10-seed stability test."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    labels = [
        "k-means++\nn_init=1",
        "k-means++\nn_init=10",
        "k-means++\nn_init=20",
        "random\nn_init=1",
        "random\nn_init=10",
        "random\nn_init=20",
    ]
    x = range(len(stability))

    # Inertia: mean +/- standard deviation
    axes[0].errorbar(
        x,
        stability["inertia_mean"],
        yerr=stability["inertia_std"],
        fmt="o",
        capsize=5,
        linewidth=1.5
    )
    axes[0].set_xticks(list(x))
    axes[0].set_xticklabels(labels, fontsize=8)
    axes[0].set_title("Inertia over 10 random seeds (lower is better)")
    axes[0].set_ylabel("Inertia mean ± std")
    axes[0].grid(True, alpha=0.25)

    # Silhouette: mean +/- standard deviation
    axes[1].errorbar(
        x,
        stability["silhouette_mean"],
        yerr=stability["silhouette_std"],
        fmt="o",
        capsize=5,
        linewidth=1.5
    )
    axes[1].set_xticks(list(x))
    axes[1].set_xticklabels(labels, fontsize=8)
    axes[1].set_title("Silhouette over 10 random seeds (higher is better)")
    axes[1].set_ylabel("Silhouette mean ± std")
    axes[1].grid(True, alpha=0.25)

    plt.suptitle(
        "Experiment 2: Stability of init and n_init "
        "(standard scaler, k=5)"
    )
    plt.tight_layout()
    plt.savefig(
        os.path.join(FIG_DIR, "11_tuning_stability.png"),
        dpi=150, bbox_inches="tight"
    )
    plt.close()


if __name__ == "__main__":
    os.makedirs(FIG_DIR, exist_ok=True)

    plot_tuning_scaler_k()
    plot_tuning_stability()

    print("Saved Step 6 figures in folder:", FIG_DIR)
    print("- 9_tuning_scaler_k.png")
    print("- 11_tuning_stability.png")