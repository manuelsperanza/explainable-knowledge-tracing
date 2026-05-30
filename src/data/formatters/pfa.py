import pandas as pd

from src.data.formatters.base import format_df_base


def format_df_pfa(df: pd.DataFrame) -> pd.DataFrame:
    df = format_df_base(df)
    df = df.rename(columns={"topic_id": "skill_id"})[["user_id", "skill_id", "correct"]]
    df["order"] = df.groupby(["user_id", "skill_id"]).cumcount() + 1
    df["answer"] = df["correct"]

    df = df.sort_values(["user_id", "skill_id", "order"])
    df["success_before"] = df.groupby(["user_id", "skill_id"])["answer"].transform(
        lambda x: x.shift(1).cumsum().fillna(0),
    )
    df["failures_before"] = df.groupby(["user_id", "skill_id"])["answer"].transform(
        lambda x: (1 - x).shift(1).cumsum().fillna(0),
    )

    return df[["user_id", "skill_id", "order",
               "answer", "success_before", "failures_before"]]
