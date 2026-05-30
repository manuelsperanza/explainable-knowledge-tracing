import pandas as pd


def format_df_base(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["correct"] = df["correct"].astype(int)
    return df
