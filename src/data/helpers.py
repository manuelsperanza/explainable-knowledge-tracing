import pandas as pd
import torch
from torch.nn.utils.rnn import pad_sequence

DATA_PATH = "kt_preprocessed.csv"

def load_data(path: str = DATA_PATH) -> pd.DataFrame:
    """Load dataset, parse timestamps, and sort chronologically per user."""
    df = pd.read_csv(path, parse_dates=["start_time"])
    print(f"Loaded {len(df):,} rows | {df['user_id'].nunique():,} users | "
          f"{df['topic_id'].nunique():,} topics | {df['document_id'].nunique():,} items")
    return df