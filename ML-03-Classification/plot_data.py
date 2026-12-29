import os
import matplotlib
matplotlib.use("Agg")   ## save image only, do not open a window
import matplotlib.pyplot as plt
import seaborn as sns

from load_data import load_data, BASE_DIR

PLOT_DIR = os.path.join(BASE_DIR, "result_plot")
FEATURE_COLS = [
    "tBodyAcc-mean()-X",
    "tBodyAcc-std()-X",
    "tGravityAcc-mean()-X",
    "tBodyGyro-mean()-X",
    "tBodyAccMag-mean()",
    "tBodyGyroMag-mean()",
]


def save_fig(name):
    path = os.path.join(PLOT_DIR, name)
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()
    print("Saved :", path)


def get_feature_cols(df, n=6):
    cols = [c for c in FEATURE_COLS if c in df.columns]
    if len(cols) >= n:
        return cols[:n]
    num_cols = [c for c in df.select_dtypes(include="number").columns if c != "subject"]
    return num_cols[:n]


def plot_histogram(df):
    ## distribution of selected numeric features
    cols = get_feature_cols(df, n=6)
    df[cols].hist(bins=40, figsize=(14, 8), color="steelblue", edgecolor="black")
    plt.suptitle("Histogram of selected features (test.csv)")
    save_fig("02_histogram.png")


def plot_correlation(df):
    ## correlation between selected features
    cols = get_feature_cols(df, n=12)
    plt.figure(figsize=(10, 8))
    sns.heatmap(df[cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1)
    plt.title("Correlation heatmap (selected features)")
    save_fig("02_correlation.png")


def plot_activity_distribution(df):
    ## how many samples in each Activity class
    if "Activity" not in df.columns:
        return
    counts = df["Activity"].value_counts()
    plt.figure(figsize=(9, 4))
    sns.barplot(x=counts.index, y=counts.values, palette="viridis")
    plt.title("Activity class distribution (test.csv)")
    plt.xlabel("Activity")
    plt.ylabel("Count")
    plt.xticks(rotation=25, ha="right")
    save_fig("02_class_distribution.png")


def plot_subject_distribution(df):
    ## how many samples per subject
    if "subject" not in df.columns:
        return
    counts = df["subject"].value_counts().sort_index()
    plt.figure(figsize=(9, 4))
    plt.bar(counts.index.astype(str), counts.values, color="darkorange")
    plt.title("Sample count by subject")
    plt.xlabel("Subject")
    plt.ylabel("Count")
    save_fig("02_subject_distribution.png")


def plot_boxplot_by_activity(df):
    ## look at selected features for each Activity class
    if "Activity" not in df.columns:
        return
    cols = get_feature_cols(df, n=6)
    order = df["Activity"].value_counts().index.tolist()
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for ax, col in zip(axes.flatten(), cols):
        sns.boxplot(x="Activity", y=col, data=df, order=order, ax=ax)
        ax.set_title(col)
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=30)
    plt.suptitle("Selected features by Activity")
    save_fig("02_boxplot_by_class.png")


def main():
    os.makedirs(PLOT_DIR, exist_ok=True)

    df = load_data()

    plot_histogram(df)
    plot_correlation(df)
    plot_activity_distribution(df)
    plot_subject_distribution(df)
    plot_boxplot_by_activity(df)


if __name__ == "__main__":
    main()