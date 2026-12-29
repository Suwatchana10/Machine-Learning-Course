import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from load_data import load_data, CSV_DIR

## ----- settings -----
TEST_SIZE = 0.2
RANDOM_STATE = 42
CLASS_NAMES = [
    "LAYING",
    "SITTING",
    "STANDING",
    "WALKING",
    "WALKING_DOWNSTAIRS",
    "WALKING_UPSTAIRS",
]

TARGET = "Activity_Label"
RAW_TARGET = "Activity"
DROP_COLS = [RAW_TARGET, "subject"]

TRAIN_FILE = os.path.join(CSV_DIR, "train_data.csv")
TEST_FILE = os.path.join(CSV_DIR, "test_data.csv")
MAPPING_FILE = os.path.join(CSV_DIR, "03_label_mapping.csv")


def get_feature_cols(df):
    ## use all numeric feature columns except subject and target
    return [c for c in df.columns if c not in DROP_COLS]


def clean_data(df):
    ## 1) drop rows that have missing values (test.csv has 0 missing rows)
    before = len(df)
    df = df.dropna().copy()
    print("Drop missing rows :", before - len(df))

    ## 2) remove duplicate rows if any
    before_dup = len(df)
    df = df.drop_duplicates().copy()
    print("Drop duplicate rows :", before_dup - len(df))
    print("Cleaned data shape :", df.shape)
    return df


def make_features(df):
    ## keep numeric features clean (no datetime columns in test.csv)
    df = df.copy()
    feature_cols = get_feature_cols(df)
    df[feature_cols] = df[feature_cols].apply(pd.to_numeric, errors="coerce")
    return df


def make_label(df):
    ## encode Activity strings into integer class labels (0..5)
    df = df.copy()
    encoder = LabelEncoder()
    encoder.fit(CLASS_NAMES)

    df[TARGET] = encoder.transform(df[RAW_TARGET].astype(str))
    mapping_df = pd.DataFrame({
        "label_id": range(len(encoder.classes_)),
        "Activity": encoder.classes_,
    })
    return df, mapping_df


def preprocess(df):
    df = clean_data(df)
    df = make_features(df)
    df, mapping_df = make_label(df)

    feature_cols = get_feature_cols(df)
    X = df[feature_cols]
    y = df[TARGET]

    ## stratify = keep the same class ratio in train and test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    return df, X_train, X_test, y_train, y_test, mapping_df


def load_train_test():
    ## used by other files : read the saved train / test csv
    ## if not found, run preprocess first
    if not (os.path.exists(TRAIN_FILE) and os.path.exists(TEST_FILE)):
        print("Train/Test file not found -> run preprocess first")
        main()
    train = pd.read_csv(TRAIN_FILE, index_col=0)
    test = pd.read_csv(TEST_FILE, index_col=0)
    feature_cols = [c for c in train.columns if c != TARGET]
    X_train, y_train = train[feature_cols], train[TARGET]
    X_test, y_test = test[feature_cols], test[TARGET]
    return X_train, X_test, y_train, y_test


def main():
    os.makedirs(CSV_DIR, exist_ok=True)

    df = load_data()
    df, X_train, X_test, y_train, y_test, mapping_df = preprocess(df)

    ## save the result
    df.to_csv(os.path.join(CSV_DIR, "03_preprocessed_data.csv"))
    mapping_df.to_csv(MAPPING_FILE, index=False)
    pd.concat([X_train, y_train], axis=1).to_csv(TRAIN_FILE)
    pd.concat([X_test, y_test], axis=1).to_csv(TEST_FILE)

    ## class count in each set
    count = pd.DataFrame({
        "train": y_train.value_counts().sort_index(),
        "test": y_test.value_counts().sort_index(),
    }).fillna(0).astype(int)
    count.index = CLASS_NAMES
    count.to_csv(os.path.join(CSV_DIR, "03_class_count.csv"))

    print("\nTrain size :", X_train.shape)
    print("Test size  :", X_test.shape)
    print("\n--- Class count ---")
    print(count)
    print("\nSaved train_data.csv and test_data.csv in result_csv/")


if __name__ == "__main__":
    main()