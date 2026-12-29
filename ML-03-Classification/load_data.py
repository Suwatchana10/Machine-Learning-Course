import os
import pandas as pd

## ----- folder settings -----
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data_")
CSV_DIR = os.path.join(BASE_DIR, "result_csv")
DATA_FILE = os.path.join(DATA_DIR, "test.csv")


def load_data(file_path=DATA_FILE):
    ## read the csv file, columns are separated by ","
    print("Loading data from :", file_path)
    df = pd.read_csv(file_path, low_memory=False)

    print("Data shape :", df.shape)
    return df


def data_summary(df):
    ## make a simple summary table for each column
    numeric_cols = df.select_dtypes(include="number").columns

    summary = pd.DataFrame(index=df.columns)
    summary["dtype"] = df.dtypes.astype(str)
    summary["count"] = df.count()
    summary["missing"] = df.isna().sum()
    summary["missing_%"] = (df.isna().mean() * 100).round(3)
    summary["mean"] = df[numeric_cols].mean().round(4)
    summary["std"] = df[numeric_cols].std().round(4)
    summary["min"] = df.min(numeric_only=True)
    summary["max"] = df.max(numeric_only=True)
    return summary


def main():
    os.makedirs(CSV_DIR, exist_ok=True)

    df = load_data()

    print("\n--- First 5 rows (last 5 columns) ---")
    print(df.iloc[:5, -5:])

    if "subject" in df.columns:
        print("\n--- Unique subjects ---")
        print(sorted(df["subject"].unique().tolist()))

    if "Activity" in df.columns:
        print("\n--- Activity counts ---")
        print(df["Activity"].value_counts())

    summary = data_summary(df)
    print("\n--- Data summary (first 10 rows) ---")
    print(summary.head(10))

    ## save the result
    summary.to_csv(os.path.join(CSV_DIR, "01_data_summary.csv"))
    df.head(20).to_csv(os.path.join(CSV_DIR, "01_data_head.csv"), index=False)
    print("\nSaved summary to result_csv/01_data_summary.csv")


if __name__ == "__main__":
    main()