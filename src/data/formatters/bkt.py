import pandas as pd

from src.data.formatters.base import format_df_base


def format_df_bkt(df: pd.DataFrame) -> pd.DataFrame:
    df = format_df_base(df)
    df = df.sort_values(["user_id", "topic_name", "start_time"])
    df["order_id"] = df.groupby(["user_id", "topic_name"]).cumcount()
    df = df.rename(columns={"topic_name": "skill_name"})
    return df[["user_id", "skill_name", "correct", "order_id"]]
