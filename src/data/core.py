import pandas as pd
from pandas import DataFrame
from sklearn.model_selection import train_test_split

DATA_PATH = "kt_preprocessed.csv"

def load_data(path: str = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["start_time"])
    print(f"Loaded {len(df):,} rows | {df['user_id'].nunique():,} users | "
          f"{df['topic_id'].nunique():,} topics | {df['document_id'].nunique():,} items")
    return df

def get_data_split(df : DataFrame) -> tuple[DataFrame, DataFrame]:
    unique_users = df["user_id"].unique()

    train_users, test_users = train_test_split(
        unique_users,
        test_size=0.2,
        random_state=17,
        shuffle=True,
    )

    train_df = df[df["user_id"].isin(train_users)]
    test_df = df[df["user_id"].isin(test_users)]
    print(f"TRAIN: Loaded {len(train_df):,} rows | {train_df['user_id'].nunique():,}"
          f" users"
          f" | {train_df['topic_id'].nunique():,} topics"
          f" | {train_df['document_id'].nunique():,} items")
    print(f"TEST: Loaded {len(test_df):,} rows | {test_df['user_id'].nunique():,} users"
          f" | {test_df['topic_id'].nunique():,} topics"
          f" | {test_df['document_id'].nunique():,} items")
    return train_df, test_df
