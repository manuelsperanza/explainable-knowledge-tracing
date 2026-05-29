from pathlib import Path

import pandas as pd
from pandas import DataFrame

from src.data.preprocessing.paths import DATA_PATH


def load_data(data_path: Path = DATA_PATH) -> tuple[DataFrame, DataFrame, DataFrame]:
    transactions = pd.read_csv(data_path / "transactions.csv")
    events = pd.read_csv(data_path / "events.csv")
    documents = pd.read_csv(data_path / "documents.csv")
    print("Transactions:", transactions.shape)
    print(transactions.head())
    print("\nEvents:", events.shape)
    print(events.head())
    print("\nDocuments:", documents.shape)
    print(documents.head())
    return transactions, events, documents


def explore_data(
    transactions: DataFrame, events: DataFrame, documents: DataFrame,
) -> None:
    print("=== Evaluation values ===")
    print(transactions["evaluation"].value_counts())
    print(f"\nNaN in evaluation: {transactions['evaluation'].isna().sum()}")
    print("\n=== Transactions with session vs challenge ===")
    print(f"With session_id: {transactions['session_id'].notna().sum()}")
    print(f"Without session_id (NaN): {transactions['session_id'].isna().sum()}")
    print(f"Challenge=True: {transactions['challenge'].sum()}")
    print("\n=== Session types ===")
    print(transactions["session_type"].value_counts(dropna=False))
    print("\n=== Unique users ===")
    print(f"In transactions: {transactions['user_id'].nunique()}")
    print(f"In events: {events['user_id'].nunique()}")
    print("\n=== Documents overview ===")
    print(f"Total documents: {len(documents)}")
    print(f"Document types: {documents['type'].nunique()}")
    print("\n=== Time range ===")
    print(
        f"Transactions: {transactions['start_time'].min()} -> "
        f"{transactions['start_time'].max()}",
    )
    print(f"Events: {events['event_date'].min()} -> {events['event_date'].max()}")
    print("\n=== Actions in events ===")
    print(events["action"].value_counts())
